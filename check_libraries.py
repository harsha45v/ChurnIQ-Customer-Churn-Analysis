import time

libraries = [
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn"
]

for library in libraries:
    start = time.time()

    try:
        __import__(library)
        elapsed = time.time() - start

        print(f"{library}: SUCCESS ({elapsed:.2f} seconds)")

    except Exception as error:
        print(f"{library}: FAILED - {error}")

