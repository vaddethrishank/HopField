"""A tiny authentication stand-in."""


def authenticate(username: str, password: str) -> bool:
    return username == "student" and password == "demo-password"
