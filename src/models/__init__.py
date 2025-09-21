"""
Model registry and public import surface.

`get_encoder("roberta")` returns a ***fresh instance*** of the encoder
class; we avoid singletons so that multiple trainers (e.g. DDP)
create their own modules.

You almost never need to import the individual backbone files elsewhere.
"""

# Import specific encoder implementations (all LoRA-enabled)
from .roberta_lora import RobertaEncoder
from .wavlm_lora import WavLMEncoder
from .timesformer_lora import TimeSformerEncoder

# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------

# Map string names to encoder classes.
# This allows dynamic lookup and instantiation via `get_encoder()`.
_ENCODERS = {
    "roberta":      RobertaEncoder,
    "wavlm":        WavLMEncoder,
    "timesformer":  TimeSformerEncoder,
}

def get_encoder(name: str, **kwargs):
    """
    Factory function to instantiate a new encoder module by name.

    Parameters
    ----------
    name : str
        Name of the encoder to instantiate (e.g., "roberta", "wavlm").
    **kwargs : dict
        Keyword arguments passed to the encoder's constructor (e.g., LoRA rank).

    Returns
    -------
    nn.Module
        A new instance of the selected encoder class.

    Raises
    ------
    ValueError
        If the requested encoder name is not registered.

    Example
    -------
    >>> txt_enc = get_encoder("roberta", r=4)   # LoRA rank=4
    """
    try:
        return _ENCODERS[name.lower()](**kwargs)
    except KeyError as e:
        raise ValueError(f"Unknown encoder '{name}'. "
                         f"Available: {list(_ENCODERS)}") from e
