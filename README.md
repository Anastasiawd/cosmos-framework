# Cosmos slow system for HAVANA VAM

This branch extends [NVIDIA Cosmos Framework](https://github.com/NVIDIA/cosmos-framework)
with the navigation slow system used by [HAVANA VAM](https://github.com/Anastasiawd/havana_vam).
It retains the upstream framework, training recipes, inference engine, and licenses.

## Navigation interface

The model consumes a navigation instruction and five historical RGB images at
2 Hz, anchored at the current slow request. It returns context embeddings and
four trajectory embeddings through `OmniMoTModel.encode_navigation_plan`.
Navigation does **not** generate or decode video.

```python
from cosmos_framework.inference.navigation import load_navigation_model, build_navigation_batch

model = load_navigation_model(
    checkpoint_path="/weights/cosmos_navigation/model",
    config_path="/weights/cosmos_navigation/config.yaml",
    processor_repository="/weights/cosmos_assets",
    cosmos_repo="/path/to/cosmos-framework", device="cuda:0",
)
batch = build_navigation_batch(model.vlm_processor, five_history_images, instruction, "cuda:0")
plan = model.encode_navigation_plan(batch)
```

The loader restores the **saved navigation architecture** and all trajectory
parameters from DCP. Supply the processor and external frozen vision encoder
bundle; a generic Cosmos3-Edge checkpoint does not include the trained navigation
queries. HAVANA's current paired fast model was aligned with slow iteration 10,000.

## Future imagination

`imagine_navigation` reuses the official `generate_samples_from_batch` sampler and
`model.decode`. It preserves the trained multimodal navigation prompt and conditions
the VAE on the latest image. Only this separate workflow loads the video VAE.

The navigation recipe uses 256×256 output, 33 frames at 10 FPS by default, UniPC
sampling with `shift=3`, and **guidance=1**. Negative-prompt CFG is not supported by
this navigation branch. HAVANA provides `scripts/eval_imagination.py` and
`configs/cosmos.yaml`, with the sampler's official argument names.

For generic upstream Cosmos generation, retain the upstream CLI:

```bash
python -m cosmos_framework.scripts.inference --help
```

## Environment and reproduction

Use HAVANA's unified Python 3.13 / torch 2.10 / CUDA 13.0 environment for paired
experiments. For the complete upstream package options and distributed training:

- [Setup](docs/setup.md)
- [Inference](docs/inference.md)
- [Training](docs/training.md)
- [Code structure](docs/code_structure.md)
- [VLN recipe](examples/toml/sft_config/vision_sft_edge_vln.toml)

`cosmos_framework/inference/navigation.py` owns the portable slow-system and
imagination interfaces. Training modifications include the four-query navigation
path, InternData window construction, instruction ranking, and A800 launch/evaluation
support. Preserve the training configuration with each checkpoint.

## License

The upstream [OpenMDW-1.1 license](LICENSE), [NOTICE](NOTICE), and component
attributions remain in force. HAVANA's parent license does not replace them.
