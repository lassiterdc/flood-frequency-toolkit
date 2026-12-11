"""Synthetic tests of fast-track reduction and analysis."""


def captions(figure):
    """The figure's texts other than the two axis names every figure draws once on its outer edges."""
    names = {figure.get_supxlabel(), figure.get_supylabel()}
    return [text for text in figure.texts if text.get_text() not in names]
