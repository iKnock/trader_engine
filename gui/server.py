import argparse
import logging

import uvicorn


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Launch the trader_engine Web GUI server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    uvicorn.run("gui.api:api", host=args.host, port=args.port, reload=args.reload)
