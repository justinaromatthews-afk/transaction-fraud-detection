import os

from backend.app import create_app

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    create_app().run(host=host, port=port)
