"""Launch from any working directory on macOS, Windows or Linux. Exactly one process owns this host's job queue."""
import argparse
import sys

if sys.version_info < (3, 11):
    sys.exit('Python 3.11 or newer is required (found %d.%d)' % sys.version_info[:2])

import uvicorn

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run('server.api:create_app', factory=True, host=args.host, port=args.port,
                workers=1, ws_max_size=65536, ws_max_queue=8)
