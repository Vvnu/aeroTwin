import random

def random_number(start: int, end: int) -> int:
    return random.randint(start, end)

print(random_number(1, 100))