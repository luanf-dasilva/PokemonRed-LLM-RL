# Pokémon Red v3 experiments

This directory starts as a copy of the tracked `v2` baseline at commit
`1d3daddcf6afe2812acc743969576d736ed9182b`. The additional
`genetic_fast_v2.py` and `local_llm/run.py` experiments come from upstream
Peter Whidden's `master` branch. Their names are retained from upstream; they
run against the files in this directory when invoked from their respective
directories. The `v2` directory remains unchanged by the cleanup branch.

The experiments require a local Pokémon Red ROM, which is not included.
The genetic and local-LLM examples also expect a local
`v3/updated_pyboy_init.state`. The local-LLM example requires the `ollama`
Python package, an Ollama server and its configured model. The genetic
example's streaming wrapper attempts to connect to an external broadcast
service when initialized. Review these upstream scripts and their settings
before running them.
