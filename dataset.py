import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class BreastDataset(Dataset):

    def __init__(
        self,
        config,
        history_masking_id=None,
        split="train",
        random_masking=False,
        curriculum_masking=False
    ):
        self.config = config

        self.history_masking_id = history_masking_id
        self.random_masking = random_masking
        self.curriculum_masking = curriculum_masking

        # Load metadata and select the requested split.
        past_visits = pd.read_csv(
            config["path_to_csv"],
            low_memory=False
        )

        self.past_visits = past_visits[
            past_visits["split"] == split
        ].reset_index(drop=True)

        self.len_data = len(self.past_visits)

        self.n_past_visits = int(config["n_past_visits"])
        self.n_future_dx = int(config["n_future_dx"])
        self.embedding_dim = int(config["input_embedding_dim"])

        self.history_years = list(
            range(-(self.n_past_visits - 1), 1)
        )

        self.label_dict = {
            "Not Malignant": 0,
            "Malignant": 1,
            "Unknown": -1,
        }

        # Fixed masking patterns:
        # 0 = available, 1 = masked.
        self.patterns = {
            0: [1, 1, 1, 1, 0],
            1: [1, 1, 1, 0, 0],
            2: [1, 1, 0, 0, 0],
            3: [1, 0, 0, 0, 0],
            4: [0, 0, 0, 0, 0],
            5: [0, 1, 0, 1, 0],
            6: [1, 1, 0, 1, 0],
        }

        if (
            history_masking_id is not None
            or curriculum_masking
        ) and self.n_past_visits != 5:
            raise ValueError(
                "Fixed masking patterns require 5 visit slots."
            )

        if (
            history_masking_id is not None
            and history_masking_id not in self.patterns
        ):
            raise ValueError(
                f"Invalid masking ID: {history_masking_id}"
            )

        self.mask_indx = 4

        self.surv_cols = [
            f"dx_{k}"
            for k in range(1, self.n_future_dx + 1)
        ]

    def __len__(self):
        return self.len_data

    def get_masking_pattern(self):

        # Fixed masking takes precedence.
        if self.history_masking_id is not None:
            return self.patterns[self.history_masking_id]

        # Independently mask each historical visit with p=0.5.
        if self.random_masking:
            return [
                int(np.random.rand() < 0.5)
                if year < 0 else 0
                for year in self.history_years
            ]

        # Curriculum masking.
        if self.curriculum_masking:
            return self.patterns[self.mask_indx]

        # No artificial masking.
        return [0] * self.n_past_visits

    def __getitem__(self, idx):

        patient_data = self.past_visits.iloc[idx]
        masking_pattern = self.get_masking_pattern()

        embeddings = []
        original_embeddings = []

        visit_mask = []
        original_visit_mask = []

        for i, history_year in enumerate(self.history_years):

            path_key = f"npy_{history_year}"
            path = patient_data[path_key]

            has_file = pd.notna(path)

            # The current examination must exist.
            if history_year == 0 and not has_file:
                raise ValueError(
                    f"Missing current examination at row {idx}"
                )

            # Load original embedding.
            if has_file:
                vec = np.load(path)[
                    :self.embedding_dim
                ].astype(np.float32)

                if vec.shape != (self.embedding_dim,):
                    raise ValueError(
                        f"Invalid embedding shape {vec.shape}: {path}"
                    )

            else:
                vec = np.zeros(
                    self.embedding_dim,
                    dtype=np.float32
                )

            # Preserve original history without artificial masking.
            original_embeddings.append(vec)
            original_visit_mask.append(0 if has_file else 1)

            # Apply artificial masking only to the model input.
            is_masked = masking_pattern[i] == 1

            if has_file and not is_masked:
                embeddings.append(vec)
                visit_mask.append(0)

            else:
                embeddings.append(
                    np.zeros_like(vec)
                )
                visit_mask.append(1)

        # Future diagnosis labels.
        labels = np.array(
            [
                self.label_dict[z]
                for z in patient_data[
                    self.surv_cols
                ].fillna("Unknown")
            ],
            dtype=np.float32
        )

        return {
            "visit_embeddings": np.stack(embeddings),
            "original_visit_embeddings": np.stack(
                original_embeddings
            ),
            "visit_mask": np.array(visit_mask),
            "original_visit_mask": np.array(
                original_visit_mask
            ),
            "viscodes": np.array(self.history_years),
            "label": labels,
        }
