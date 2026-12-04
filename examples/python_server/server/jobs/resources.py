"""T12 resource-aware admission and model lifecycle for a single host (no external scheduler).

ResourceManager
* Memory pools (T13C, `pool_mode()`): 'unified' on Apple silicon (darwin/arm64), where RAM and GPU memory are
  one pool, so a job's RAM and VRAM costs are charged once to the single budget; 'dedicated' on other hosts with
  a non-CPU device and a known VRAM size (`resource_vram_budget_mb`, or nvidia-smi when present), where VRAM is
  a separate budget; 'unknown' when VRAM telemetry is missing, where VRAM costs are charged to host RAM
  (conservative); 'cpu' when the device is cpu, where VRAM costs are ignored.
* budget = configured `resource_memory_budget_mb`, else detected host total (psutil, optional), else the
  conservative `resource_fallback_budget_mb`; minus `resource_reserve_mb` for the OS, Node/Adonis and buffers.
* Admission is static accounting (per-kind job cost + resident model cost) plus dynamic host pressure with
  hysteresis: non-live work stops above `resource_pressure_high` and resumes only below `resource_pressure_low`.
  Live work is never blocked by pressure (only by the memory budget and the global live limit) to protect
  live latency.
* `admit(kinds, claim)` filters the admissible kinds, claims one job and reserves it under one lock, so
  concurrent workers can never overcommit. Reservations are released only when execution really ended
  (completion, failure, cancellation after the handler returned, or confirmed termination).
* Starvation aging: once the oldest queued job of a kind has waited `resource_starvation_sec` and still does
  not fit, other non-live kinds of the same or lower priority stop bypassing it until it fits.
* A job whose cost exceeds the whole budget is admitted only when nothing else holds a reservation, so it
  runs alone instead of waiting forever.

ModelRegistry
* Deduplicates concurrent loads (one lock per model), counts active users, evicts only idle unused models,
  and never reports memory as released unless the provider confirmed the unload.
"""
import asyncio
import logging
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from .store import CapacityError

log = logging.getLogger(__name__)
MB = 1024 * 1024


class Overloaded(CapacityError):
    """Structured overload: `code` in queue_full | draining | live_capacity; maps to 429/503.
    Memory pressure never raises this: it only defers admission of queued work."""
    def __init__(self, code, message, *, retry_after=10, status=429, **extra):
        super().__init__(message)
        self.code, self.retry_after, self.status, self.extra = code, retry_after, status, extra

    def body(self):
        return {'error': 'overloaded', 'reason': self.code, 'message': str(self), 'retry_after': self.retry_after,
                **self.extra}


def unified_memory():
    return sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64')


def accelerator_info(settings, unified, vram=None):
    """Classify the host without importing torch/CUDA in the server process (engines probe in their own workers).

    apple_unified: GPU memory is the RAM budget. cpu: configured device 'cpu', no accelerator assumed.
    dedicated_or_cpu: 'auto'/'cuda' elsewhere; the worker picks CUDA if present and falls back to CPU. Dedicated
    VRAM is not budgeted separately: job costs are charged to host RAM, which is conservative for both cases."""
    device = str(getattr(settings, 'device', 'auto') or 'auto').lower()
    if device == 'cpu':
        return {'kind': 'cpu', 'device': device, 'shares_memory_budget': False, 'metrics_available': False}
    if unified:
        return {'kind': 'apple_unified', 'device': device, 'shares_memory_budget': True}
    vram = vram or {}
    budgeted = bool(vram.get('budgeted'))
    return {'kind': 'dedicated_or_cpu', 'device': device, 'shares_memory_budget': False,
            'vram_budgeted': budgeted, 'metrics_available': bool(vram.get('available'))}


class VramProbe:
    """Dedicated GPU memory through `nvidia-smi` when it is on PATH (first GPU). Never imports torch or CUDA.

    The command runs in a background thread so admission never waits on it; until the first answer arrives,
    and whenever the tool is missing or fails, VRAM telemetry is reported unavailable (never guessed)."""
    QUERY = ('--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits')

    def __init__(self, interval=10.0, timeout=2.0, clock=time.monotonic, runner=None, which=shutil.which):
        self.interval, self.timeout, self.clock = interval, timeout, clock
        self.runner = runner or self._run
        self.which = which
        self.cache = {'available': False, 'source': 'pending'}
        self.at = None
        self.busy = False
        self.lock = threading.Lock()

    def _run(self, tool):
        return subprocess.run([tool, *self.QUERY], capture_output=True, text=True, timeout=self.timeout,
                              check=True).stdout

    @staticmethod
    def parse(text):
        for line in (text or '').splitlines():
            parts = [x.strip() for x in line.split(',')]
            if len(parts) >= 2:
                try:
                    total, used = int(float(parts[0])), int(float(parts[1]))
                except ValueError:
                    continue
                if total > 0:
                    return {'available': True, 'total_mb': total, 'used_mb': used,
                            'free_mb': max(0, total - used), 'pressure': round(used / total, 4),
                            'source': 'nvidia-smi'}
        return {'available': False, 'source': 'unparsed'}

    def refresh(self):
        tool = self.which('nvidia-smi')
        if not tool:
            result = {'available': False, 'source': 'no_tool'}
        else:
            try:
                result = self.parse(self.runner(tool))
            except Exception as exc:   # missing driver, timeout, non-zero exit: unavailable, not zero
                log.debug('vram probe failed: %s', exc)
                result = {'available': False, 'source': 'probe_failed'}
        with self.lock:
            self.cache, self.at, self.busy = result, self.clock(), False
        return result

    def sample(self, background=True):
        with self.lock:
            stale = self.at is None or self.clock() - self.at >= self.interval
            start = stale and not self.busy
            if start:
                self.busy = True
            cached = self.cache
        if start:
            if background:
                threading.Thread(target=self.refresh, name='vram-probe', daemon=True).start()
            else:
                return self.refresh()
        return cached


class MetricsProvider:
    """Host metrics through psutil when installed; None fields mean unavailable (never guessed)."""
    def __init__(self):
        try:
            import psutil
        except Exception:
            psutil = None
        self.psutil = psutil
        if psutil is not None:
            try:
                psutil.cpu_percent(None)   # prime the non-blocking CPU sampler
            except Exception:
                pass

    def sample(self):
        p = self.psutil
        if p is None:
            return {'available': False}
        try:
            vm = p.virtual_memory()
            return {'available': True, 'total_mb': vm.total // MB, 'available_mb': vm.available // MB,
                    'memory_pressure': round(1 - vm.available / vm.total, 4) if vm.total else None,
                    'cpu': round(p.cpu_percent(None) / 100, 4)}
        except Exception as exc:
            log.debug('metrics unavailable: %s', exc)
            return {'available': False}


@dataclass
class Reservation:
    job_id: str
    kind: str
    owner: str
    mb: int
    since: float
    vram_mb: int = 0   # charged to the dedicated VRAM budget (0 unless pool_mode() == 'dedicated')


class ResourceManager:
    def __init__(self, settings, metrics=None, clock=time.monotonic, wall=time.time, vram=None):
        self.settings = settings
        self.metrics = metrics if metrics is not None else MetricsProvider()
        self.vram = vram
        self.clock, self.wall = clock, wall
        self.enabled = getattr(settings, 'resource_admission', True)
        self.lock = threading.Lock()
        self.reservations: dict[str, Reservation] = {}
        self.models = None            # ModelRegistry, attached by the service (resident model memory)
        self.draining = False
        self.pressured = False
        self.last_sample, self.sampled_at = {'available': False}, None
        self.rejections = {}          # reason -> count (admission decisions that deferred work)
        self.unified = unified_memory()
        self.vram_sample = {'available': False, 'source': 'disabled'}
        if self.vram is None and getattr(settings, 'resource_vram_probe', False) and not self.unified \
                and self._device() != 'cpu':
            self.vram = VramProbe(getattr(settings, 'resource_vram_probe_interval_sec', 10), clock=clock)

    def _device(self):
        return str(getattr(self.settings, 'device', 'auto') or 'auto').lower()

    def pool_mode(self):
        """cpu | unified | dedicated | unknown (see the module docstring)."""
        if self._device() == 'cpu':
            return 'cpu'
        if self.unified:
            return 'unified'
        return 'dedicated' if self.vram_budget()[0] is not None else 'unknown'

    def vram_budget(self):
        """(usable MB or None, source). Never guessed: configured, else probed, else unavailable."""
        s = self.settings
        if self._device() == 'cpu' or self.unified:
            return None, 'not_applicable'
        total, source = getattr(s, 'resource_vram_budget_mb', None), 'configured'
        if total is None and self.vram_sample.get('available'):
            total, source = self.vram_sample.get('total_mb'), self.vram_sample.get('source', 'probe')
        if total is None:
            return None, 'unavailable'
        return max(0, int(total) - int(getattr(s, 'resource_vram_reserve_mb', 0))), source

    # ---- configuration --------------------------------------------------------------------------------------
    def job_vram_cost(self, kind):
        costs = getattr(self.settings, 'resource_job_vram_costs_mb', None) or {}
        return int(costs.get(kind, 0))

    def charges(self, kind):
        """(RAM MB, dedicated VRAM MB) charged for one running job of `kind`; never counted twice."""
        costs = getattr(self.settings, 'resource_job_costs_mb', None) or {}
        ram, vram = int(costs.get(kind, 512)), self.job_vram_cost(kind)
        mode = self.pool_mode()
        if mode == 'cpu':
            return ram, 0
        if mode == 'dedicated':
            return ram, vram
        return ram + vram, 0    # unified: one pool; unknown: no VRAM telemetry, charge host RAM

    def cost(self, kind):
        return self.charges(kind)[0]

    @property
    def live_limit(self):
        s = self.settings
        return getattr(s, 'resource_max_live_sessions', None) or s.live_sessions

    def sample(self, force=False):
        now = self.clock()
        interval = getattr(self.settings, 'resource_metrics_interval_sec', 2)
        if force or self.sampled_at is None or now - self.sampled_at >= interval:
            self.last_sample, self.sampled_at = self.metrics.sample(), now
            if self.vram is not None:
                try:
                    self.vram_sample = self.vram.sample()
                except Exception as exc:
                    log.debug('vram sample failed: %s', exc)
                    self.vram_sample = {'available': False, 'source': 'probe_failed'}
            self._update_pressure()
        return self.last_sample

    def budget(self):
        s, m = self.settings, self.last_sample
        total = getattr(s, 'resource_memory_budget_mb', None)
        source = 'configured'
        if total is None and m.get('available') and m.get('total_mb'):
            total, source = m['total_mb'], 'detected'
        elif total is None:
            total, source = getattr(s, 'resource_fallback_budget_mb', 8192), 'fallback'
        return max(0, int(total) - int(getattr(s, 'resource_reserve_mb', 0))), source

    def _update_pressure(self):
        s, m = self.settings, self.last_sample
        gpu = self.vram_sample.get('pressure') if self.vram_sample.get('available') and \
            self.pool_mode() == 'dedicated' else None
        if not m.get('available') and gpu is None:
            self.pressured = False    # no metrics: static budget accounting alone (conservative fallback)
            return
        high, low = getattr(s, 'resource_pressure_high', .9), getattr(s, 'resource_pressure_low', .8)
        cpu_high = getattr(s, 'resource_cpu_high', .95)
        mem, cpu = (m.get('memory_pressure'), m.get('cpu')) if m.get('available') else (None, None)
        over = (mem is not None and mem >= high) or (cpu is not None and cpu >= cpu_high) or \
            (gpu is not None and gpu >= high)
        under = (mem is None or mem <= low) and (cpu is None or cpu <= min(low, cpu_high)) and \
            (gpu is None or gpu <= low)
        if over:
            self.pressured = True
        elif self.pressured and under:
            self.pressured = False

    def committed(self):
        resident = self.models.resident_mb() if self.models is not None else 0
        if self.models is not None and self.pool_mode() in ('unified', 'unknown'):
            resident += self.models.resident_vram_mb()   # same pool (unified) or no VRAM telemetry (unknown)
        return sum(r.mb for r in self.reservations.values()) + resident

    def committed_vram(self):
        resident = self.models.resident_vram_mb() if self.models is not None and \
            self.pool_mode() == 'dedicated' else 0
        return sum(r.vram_mb for r in self.reservations.values()) + resident

    def running_kind(self, kind):
        return sum(1 for r in self.reservations.values() if r.kind == kind)

    # ---- admission ------------------------------------------------------------------------------------------
    def _defer(self, reason):
        self.rejections[reason] = self.rejections.get(reason, 0) + 1

    def _fits(self, kind, budget, committed):
        if not self.reservations:
            return True     # an oversized job runs alone instead of waiting forever
        ram, vram = self.charges(kind)
        if committed + ram > budget:
            return False
        if vram:
            vbudget, _ = self.vram_budget()
            if vbudget is not None and self.committed_vram() + vram > vbudget:
                return False
        return True

    def admissible(self, kinds, queued=None):
        """Kinds a worker may claim now. `queued` = store.queued_since() for starvation aging."""
        if self.draining:
            return []
        if not self.enabled:
            return list(kinds)
        self.sample()
        budget, _ = self.budget()
        committed = self.committed()
        starving = self._starving(queued or {}, budget, committed)
        allowed = []
        for kind in kinds:
            if kind == 'live':
                if self.running_kind('live') >= self.live_limit:
                    self._defer('live_capacity')
                    continue
            else:
                if self.pressured:
                    self._defer('pressure')
                    continue
                if starving and kind not in starving and self._blocked_by(kind, starving, queued):
                    self._defer('starvation_guard')
                    continue
            if not self._fits(kind, budget, committed):
                self._defer('memory')
                continue
            allowed.append(kind)
        return allowed

    def _starving(self, queued, budget, committed):
        limit = getattr(self.settings, 'resource_starvation_sec', 120)
        now = self.wall()
        return {kind for kind, (created, _) in queued.items()
                if kind != 'live' and now - created >= limit and not self._fits(kind, budget, committed)}

    @staticmethod
    def _blocked_by(kind, starving, queued):
        from . import policy
        mine = policy.priority_for(kind)
        return any(queued[s][1] <= mine or policy.priority_for(s) <= mine for s in starving)

    def admit(self, kinds, claim, queued=None):
        """Atomically: filter kinds, claim one job (claim(kinds) -> job | None) and reserve it."""
        with self.lock:
            allowed = self.admissible(kinds, queued)
            if not allowed:
                return None
            job = claim(allowed)
            if job is not None:
                self._reserve(job['id'], job['kind'], job.get('owner', ''))
            return job

    def _reserve(self, job_id, kind, owner):
        ram, vram = self.charges(kind)
        self.reservations[job_id] = Reservation(job_id, kind, owner, ram, self.clock(), vram)

    def release(self, job_id):
        with self.lock:
            return self.reservations.pop(job_id, None) is not None

    # ---- submission-side limits (shared by legacy and unified APIs) -----------------------------------------
    def check_submit(self, kind, counts, active_live):
        if self.draining:
            raise Overloaded('draining', 'Server is draining; not accepting new jobs', status=503, retry_after=30)
        limit = getattr(self.settings, 'resource_max_queued', 1000)
        if counts.get('queued', 0) >= limit:
            raise Overloaded('queue_full', 'Global queue limit reached; retry later', queued=counts.get('queued', 0),
                             limit=limit)
        if kind == 'live' and active_live >= self.live_limit:
            raise Overloaded('live_capacity', 'Global live session limit reached', retry_after=5,
                             limit=self.live_limit)

    # ---- status ---------------------------------------------------------------------------------------------
    def snapshot(self):
        m = self.sample()
        budget, source = self.budget()
        committed = self.committed()
        by_kind = {}
        for r in self.reservations.values():
            k = by_kind.setdefault(r.kind, {'jobs': 0, 'reserved_mb': 0})
            k['jobs'] += 1
            k['reserved_mb'] += r.mb
            if r.vram_mb:
                k['reserved_vram_mb'] = k.get('reserved_vram_mb', 0) + r.vram_mb
        mode = self.pool_mode()
        vbudget, vsource = self.vram_budget()
        vcommitted = self.committed_vram()
        vram = {'pool_mode': mode, 'budget_mb': vbudget, 'budget_source': vsource,
                'reserve_mb': getattr(self.settings, 'resource_vram_reserve_mb', 0) if vbudget is not None else None,
                'committed_mb': vcommitted if mode == 'dedicated' else None,
                'free_mb': max(0, vbudget - vcommitted) if vbudget is not None else None,
                'telemetry': {k: v for k, v in self.vram_sample.items()}}
        accel = accelerator_info(self.settings, self.unified,
                                 {'budgeted': mode == 'dedicated', 'available': self.vram_sample.get('available')})
        accel['pool_mode'] = mode
        metrics = {k: v for k, v in m.items() if k != 'available'}
        return {
            'admission': 'draining' if self.draining else ('pressure' if self.pressured else
                                                            'open' if self.enabled else 'disabled'),
            'memory': {'budget_mb': budget, 'budget_source': source,
                       'reserve_mb': getattr(self.settings, 'resource_reserve_mb', 0),
                       'committed_mb': committed, 'free_mb': max(0, budget - committed),
                       'unified': self.unified},
            'host': {'metrics_available': bool(m.get('available')), **metrics},
            'accelerator': accel, 'vram': vram,
            'reservations': by_kind, 'live': {'active': self.running_kind('live'), 'limit': self.live_limit},
            'deferred': dict(self.rejections),
        }


@dataclass
class ModelState:
    key: str
    cost_mb: int = 0
    vram_mb: int = 0
    state: str = 'unloaded'       # unloaded | loading | loaded | unloading | unload_unconfirmed | provider_managed
    refs: int = 0
    loads: int = 0
    last_used: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


class ModelRegistry:
    """Reuses loaded models; one in-flight load per model; idle eviction only for unused models."""
    RESIDENT = ('loading', 'loaded', 'unloading', 'unload_unconfirmed', 'provider_managed')

    def __init__(self, settings, clock=time.monotonic):
        self.settings, self.clock = settings, clock
        self.models: dict[str, ModelState] = {}
        self.unloaders = {}

    def _state(self, key):
        if key not in self.models:
            costs = getattr(self.settings, 'resource_model_costs_mb', None) or {}
            vram = getattr(self.settings, 'resource_model_vram_costs_mb', None) or {}
            self.models[key] = ModelState(key, int(costs.get(key, 0)), int(vram.get(key, 0)))
        return self.models[key]

    def mark(self, key, state, unloader=None):
        """Registers a model a provider already loaded (or manages itself) without loading it again."""
        m = self._state(key)
        m.state, m.last_used = state, self.clock()
        if state == 'loaded':
            m.loads += 1
        if unloader is not None:
            self.unloaders[key] = unloader

    async def acquire(self, key, loader=None):
        """Marks the model in use; loads it once if needed (concurrent callers wait for the same load)."""
        m = self._state(key)
        m.refs += 1
        m.last_used = self.clock()
        if m.state in ('loaded', 'provider_managed') or loader is None:
            return m
        try:
            async with m.lock:
                if m.state not in ('loaded', 'provider_managed'):
                    m.state = 'loading'
                    try:
                        await loader()
                    except BaseException:
                        m.state = 'unloaded'
                        raise
                    m.state = 'loaded'
                    m.loads += 1
        except BaseException:
            m.refs -= 1
            raise
        return m

    def hold(self, key):
        """Synchronous use marker for a model a provider loads itself (e.g. the persistent Whisper worker)."""
        m = self.models.get(key)
        if m is not None:
            m.refs += 1
            m.last_used = self.clock()

    def reloaded(self, key):
        """The provider reloaded an evicted model on demand: charge it again."""
        m = self.models.get(key)
        if m is not None and m.state == 'unloaded':
            m.state = 'loaded'
            m.loads += 1

    def release(self, key):
        m = self.models.get(key)
        if m is not None and m.refs > 0:
            m.refs -= 1
            m.last_used = self.clock()

    def resident_mb(self):
        return sum(m.cost_mb for m in self.models.values() if m.state in self.RESIDENT)

    def resident_vram_mb(self):
        return sum(m.vram_mb for m in self.models.values() if m.state in self.RESIDENT)

    async def evict_idle(self):
        """Unloads loaded models with no users idle past model_idle_evict_sec. Returns evicted keys."""
        idle = getattr(self.settings, 'model_idle_evict_sec', 0)
        if not idle:
            return []
        evicted, now = [], self.clock()
        for key, m in list(self.models.items()):
            unloader = self.unloaders.get(key)
            if m.state != 'loaded' or m.refs or unloader is None or now - m.last_used < idle:
                continue
            async with m.lock:
                if m.refs or m.state != 'loaded':
                    continue      # became active while waiting: active models are never evicted
                m.state = 'unloading'
                try:
                    confirmed = bool(await unloader())
                except Exception as exc:
                    log.warning('model %s unload failed: %s', key, exc)
                    confirmed = False
                # Memory counts as released only on provider confirmation; otherwise it stays charged.
                m.state = 'unloaded' if confirmed else 'unload_unconfirmed'
                if confirmed:
                    evicted.append(key)
        return evicted

    def snapshot(self):
        return {k: {'state': m.state, 'active': m.refs, 'loads': m.loads, 'cost_mb': m.cost_mb,
                    'idle_sec': round(self.clock() - m.last_used, 1) if m.last_used else None}
                for k, m in self.models.items()}
