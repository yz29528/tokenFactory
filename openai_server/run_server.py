from pathlib import Path
import sys
from typing import Optional, Sequence

from aiohttp import web

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai_server.app import create_app
from openai_server.config import ServerConfig, parse_args


def run_server(server_config: ServerConfig) -> None:
    """启动 OpenAI 兼容 HTTP 推理服务并阻塞运行直到收到退出信号。"""
    app = create_app(server_config)
    web.run_app(
        app,
        host=server_config.host,
        port=server_config.port,
        print=lambda msg: print(msg, flush=True),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    server_config = parse_args(argv)
    run_server(server_config)


if __name__ == "__main__":
    main()
