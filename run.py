"""Launch from any working directory. Exactly one process owns this Mac's GPU queue."""
import argparse

import uvicorn

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run('server.api:create_app', factory=True, host=args.host, port=args.port,
                workers=1, ws_max_size=65536, ws_max_queue=8)
