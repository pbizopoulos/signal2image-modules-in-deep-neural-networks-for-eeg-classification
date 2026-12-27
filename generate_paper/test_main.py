# Copyright (c) 2026- Paschalis Bizopoulos
"""Check the generated manuscript against its expected SHA-256 hash."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from manuscript import check_pdf

import generate_paper

if TYPE_CHECKING:
    import pytest


_EXPECTED_MS_PDF_SHA256 = (
    "6ea5ebf2f163003382f70ab4ee4dcbac47e20307395e0d316a94fe9438812268"
)


def test_manuscript_pdf_should_match_the_expected_sha256_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate the manuscript and compare its bytes with the pinned baseline."""
    output = tmp_path / generate_paper.RUNTIME_DIR.relative_to(Path.home())
    monkeypatch.setattr(generate_paper, "RUNTIME_DIR", output)
    repository = "signal2image-modules-in-deep-neural-networks-for-eeg-classification"
    pdf = tmp_path / "github.com/pbizopoulos" / repository / "generate_paper/tmp/ms.pdf"
    check_pdf(
        lambda: generate_paper.main(smoke=True), tmp_path, pdf, _EXPECTED_MS_PDF_SHA256
    )


def test_signal_image_should_map_each_sample_to_one_inverted_pixel() -> None:
    """The maximum must reach the top row without wrapping to the bottom."""
    signals = torch.tensor(
        [
            [[-1885.0, -902.0, 81.0, 1064.0, 2047.0]],
            [[2047.0, 1064.0, 81.0, -902.0, -1885.0]],
        ]
    )
    diagonal = 255 * torch.eye(5)
    expected = torch.stack([diagonal.flip(0), diagonal]).unsqueeze(1)
    torch.testing.assert_close(generate_paper.signal_image(signals), expected)
