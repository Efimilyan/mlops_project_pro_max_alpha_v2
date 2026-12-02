import json
from pathlib import Path

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    @staticmethod
    def auto_complete_config(config):
        settings = json.loads((Path(__file__).resolve().parents[1] / "search.json").read_text())
        dim, k = settings["embedding_dim"], settings["top_k"]
        if any(type(value) is not int or value < 1 for value in (dim, k)):
            raise ValueError("embedding_dim and top_k must be positive integers")
        config.add_input({"name": "EMBEDDING", "data_type": "TYPE_FP32", "dims": [dim]})
        config.add_output({"name": "NEIGHBOR_IDS", "data_type": "TYPE_INT64", "dims": [k]})
        return config

    def initialize(self, args):
        config = json.loads(args["model_config"])
        self.dim = pb_utils.get_input_config_by_name(config, "EMBEDDING")["dims"][0]
        self.k = pb_utils.get_output_config_by_name(config, "NEIGHBOR_IDS")["dims"][0]
        index_path = config["parameters"]["index_path"]["string_value"]
        metadata = json.loads(Path(index_path).with_suffix(".json").read_text())
        self.encoder = [metadata["repo_id"].encode(), metadata["revision"].encode()]
        self.index = faiss.read_index(index_path)
        if self.index.d != self.dim:
            raise pb_utils.TritonModelException(
                f"index dim {self.index.d} != config dim {self.dim}"
            )
        if self.index.ntotal < self.k:
            raise pb_utils.TritonModelException(f"index has only {self.index.ntotal} vectors")
        pb_utils.Logger.log_info(
            f"knn_search: loaded {index_path}: {self.index.ntotal} vectors, dim {self.index.d}"
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            encoder = pb_utils.get_input_tensor_by_name(request, "ENCODER").as_numpy().tolist()
            if encoder != self.encoder:
                expected = b"@".join(self.encoder).decode()
                responses.append(self._error(f"encoder mismatch: index requires {expected}"))
                continue
            vec = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if vec.shape != (self.dim,):
                responses.append(self._error(f"EMBEDDING must have shape [{self.dim}], got {list(vec.shape)}"))
                continue
            if not np.all(np.isfinite(vec)):
                responses.append(self._error("EMBEDDING contains NaN or Inf"))
                continue
            _, ids = self.index.search(np.ascontiguousarray(vec, dtype=np.float32).reshape(1, -1), self.k)
            out = pb_utils.Tensor("NEIGHBOR_IDS", ids[0].astype(np.int64))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses

    @staticmethod
    def _error(message):
        return pb_utils.InferenceResponse(output_tensors=[], error=pb_utils.TritonError(message))
