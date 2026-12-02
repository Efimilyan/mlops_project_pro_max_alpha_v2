from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import tritonclient.http as httpclient

if TYPE_CHECKING:
    from sop_search.embedding import ModelSpec

MODEL_NAME = "knn_search"
INPUT_NAME = "EMBEDDING"
OUTPUT_NAME = "NEIGHBOR_IDS"
DEFAULT_URL = "localhost:8000"


def connect(url: str = DEFAULT_URL) -> httpclient.InferenceServerClient:
    return httpclient.InferenceServerClient(url=url)


def search(client: httpclient.InferenceServerClient, vec: np.ndarray, encoder: ModelSpec) -> list[int]:
    vec = np.asarray(vec, dtype=np.float32)
    inp = httpclient.InferInput(INPUT_NAME, list(vec.shape), "FP32")
    inp.set_data_from_numpy(vec)
    identity = np.array([encoder.repo_id, encoder.revision], dtype=object)
    enc = httpclient.InferInput("ENCODER", list(identity.shape), "BYTES")
    enc.set_data_from_numpy(identity)
    out = httpclient.InferRequestedOutput(OUTPUT_NAME)
    result = client.infer(MODEL_NAME, inputs=[inp, enc], outputs=[out])
    return [int(i) for i in result.as_numpy(OUTPUT_NAME)]
