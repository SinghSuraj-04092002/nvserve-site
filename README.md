# nvserve.in

This repository hosts the website of **NVserve**, <https://nvserve.in>, on GitHub Pages.

NVserve runs 70B-class and large mixture-of-experts LLMs on an ordinary system with 4–8 GB
of RAM and no GPU, by streaming the weights from the SSD one layer at a time. It serves them
through the OpenAI API.

## Install NVserve

```bash
pip install nvserve
```

On Ubuntu 23.04+ and Debian 12+, use `pipx install nvserve`. See
[Installation](https://nvserve.in/getting-started/installation/) and the
[Quick start](https://nvserve.in/getting-started/quickstart/), or the package on
[PyPI](https://pypi.org/project/nvserve/).

## About this repository

It contains only the built website: static HTML, CSS and JavaScript. The site is generated
from NVserve's documentation with [MkDocs](https://www.mkdocs.org) and the
[Material](https://squidfunk.github.io/mkdocs-material/) theme, and every deploy replaces the
contents of this branch. Changes made here directly are overwritten by the next deploy.

## License

Copyright (c) 2026 Suraj Singh.

NVserve and this website are licensed under either of

- the [Apache License, Version 2.0](LICENSE-APACHE), or
- the [MIT license](LICENSE-MIT),

at your option. The 3D landing page uses [Three.js](https://threejs.org), under the MIT
license (`assets/vendor/three/LICENSE`).
