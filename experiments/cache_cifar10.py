"""Prepare official CIFAR-10 files and CLIP pixel caches before offline cluster jobs."""

from fedlora_attacks.data.cifar10 import main

if __name__ == "__main__":
    main()
