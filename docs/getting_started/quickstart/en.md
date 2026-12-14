# Quickstart

[中文](/getting_started/quickstart/zh.md){ .md-button }

Currently the recommended way to start ***vLLM-MetaX*** is via *docker*.

- If you want to use docker, follow the [Deployment guide](../deployment/README.md) for the full steps.
- If you want to build the latest vllm-metax from source, refer to [Build from source](../installation/en.md#build-from-source).
- If you want to install a released vllm-metax wheel, refer to [Install the Release Wheel](../installation/en.md#install-the-release-wheel).

!!! note
    After v0.11.2, vllm-metax moved its `_C` and `_moe_C` kernels into a separate package named `mcoplib`.

    **mcoplib** is open-sourced at [MetaX-mcoplib](https://github.com/MetaX-MACA/mcoplib) and would maintain its own release cycle. Please always install the corresponding version of mcoplib when using vLLM-MetaX.

    Though the *csrc* folder is still kept in this repo for development convenience, and there is no guarantee that the code is always in sync with mcoplib. Not only the performance but also the correctness may differ from mcoplib. 

    ***Please always use mcoplib for production usage.***

## Releases

*Below is version mapping to released plugin and mcoplib with maca*:

--8<-- "docs/getting_started/quickstart/releases.inc.md:en-header"
--8<-- "docs/getting_started/quickstart/releases.inc.md:rows"

!!! warning "Usage Warning"
    **vLLM-MetaX is out of box via docker images provided above.**

    All the vllm tests are based on the related maca version. Using incorresponding version of maca for vllm may cause unexpected bugs or errors. This is not guaranteed.
