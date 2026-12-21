"""Production WSGI entry point; resource failures deliberately abort startup."""

from app import create_app


app = create_app()
