from pathlib import Path
from collections import defaultdict
import argparse
import csv
import os
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


# ============================================================
# Make sure Mirai registers all datasets/models/transformers
# ============================================================

import onconet.datasets          # noqa: F401
import onconet.models            # noqa: F401
import onconet.transformers      # noqa: F401

import onconet.datasets.factory as dataset_factory
import onconet.models.factory as model_factory
import onconet.transformers.factory as transformer_factory
import onconet.utils.parsing as parsing

from onconet.learn.utils import ignore_None_collate
from onconet.learn.train import prepare_batch


# ============================================================
# Custom args
# ============================================================

def parse_custom_args():
    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument(
        "--metadata-csv",
        type=Path,
        required=True,
        help="Mirai view-level CSV. Example: mirai_view_metadata_png16_ALL.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./mirai_embeddings"),
        help="Where to save NPZ and metadata CSV outputs.",
    )

    parser.add_argument(
        "--chunk-id",
        type=int,
        default=0,
        help="Optional 0-based chunk id. For 10 chunks use 0..9.",
    )

    parser.add_argument(
        "--num-chunks",
        type=int,
        default=10,
        help="Total chunks if --chunk-id is used.",
    )

    parser.add_argument(
        "--force-all-test",
        action="store_true",
        default=True,
        help="Force split_group=test and dummy labels so all exams are loaded.",
    )

    parser.add_argument(
        "--keep-labels",
        action="store_true",
        default=False,
        help="Use existing years_to_cancer/followup labels instead of dummy labels.",
    )

    parser.add_argument(
        "--save-float16",
        action="store_true",
        default=False,
        help="Save embeddings as float16 to reduce file size.",
    )

    # Keep unknown args for Mirai parser, e.g. --cuda, --batch_size, --num_workers
    custom_args, mirai_unknown_args = parser.parse_known_args()

    return custom_args, mirai_unknown_args


# ============================================================
# Metadata chunking
# ============================================================

REQUIRED_VIEW_COLUMNS = [
    "patient_id",
    "exam_id",
    "laterality",
    "view",
    "file_path",
    "years_to_cancer",
    "years_to_last_followup",
    "split_group",
]


def read_csv_rows(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    return rows, fieldnames


def write_csv_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_chunk_metadata(custom_args):
    """
    Mirai dataset requires one row per view.

    For embedding extraction, labels are not used by the forward pass.
    We force:
        years_to_cancer = 100
        years_to_last_followup = 10
        split_group = test
    so the Mirai dataset loader does not drop unlabeled rows.
    """
    rows, fieldnames = read_csv_rows(custom_args.metadata_csv)

    missing = set(REQUIRED_VIEW_COLUMNS) - set(fieldnames)
    if missing:
        raise ValueError(
            "Metadata CSV is missing required Mirai columns: "
            + ", ".join(sorted(missing))
        )

    exam_to_rows = defaultdict(list)

    for row in rows:
        key = (row["patient_id"], row["exam_id"])
        exam_to_rows[key].append(row)

    exam_keys = sorted(exam_to_rows.keys())

    if custom_args.chunk_id is not None:
        if custom_args.chunk_id < 0 or custom_args.chunk_id >= custom_args.num_chunks:
            raise ValueError(
                f"Invalid chunk-id={custom_args.chunk_id}. "
                f"For num-chunks={custom_args.num_chunks}, use "
                f"0..{custom_args.num_chunks - 1}."
            )

        selected_exam_keys = [
            key for i, key in enumerate(exam_keys)
            if i % custom_args.num_chunks == custom_args.chunk_id
        ]

        chunk_tag = f"chunk{custom_args.chunk_id:02d}_of_{custom_args.num_chunks}"
    else:
        selected_exam_keys = exam_keys
        chunk_tag = "ALL"

    selected_rows = []

    output_fieldnames = list(fieldnames)

    # Ensure required columns are present in output fieldnames.
    for col in REQUIRED_VIEW_COLUMNS:
        if col not in output_fieldnames:
            output_fieldnames.append(col)

    for key in selected_exam_keys:
        exam_rows = exam_to_rows[key]

        for row in exam_rows:
            out = dict(row)

            if custom_args.force_all_test:
                out["split_group"] = "test"

            if not custom_args.keep_labels:
                out["years_to_cancer"] = "100"
                out["years_to_last_followup"] = "10"

            selected_rows.append(out)

    out_csv = custom_args.output_dir / f"mirai_metadata_for_embedding_{chunk_tag}.csv"
    write_csv_rows(out_csv, selected_rows, output_fieldnames)

    print("============================================================")
    print(f"Original view rows:      {len(rows)}")
    print(f"Original exams:          {len(exam_keys)}")
    print(f"Selected exams:          {len(selected_exam_keys)}")
    print(f"Selected view rows:      {len(selected_rows)}")
    print(f"Temporary metadata CSV:  {out_csv.resolve()}")
    print("============================================================")

    return out_csv, chunk_tag


# ============================================================
# Build Mirai args
# ============================================================

def build_mirai_args(metadata_csv, mirai_unknown_args):
    """
    Use Mirai's official validation defaults:
      model_name = mirai_full
      dataset = csv_mammo_risk_all_full_future
      img_size = 1664 x 2048
      img_mean = 7047.99
      img_std = 12005.5

    You can override with extra Mirai flags after this script's args.
    """
    default_mirai_args = [
        "--model_name", "mirai_full",
        "--img_encoder_snapshot", "snapshots/mgh_mammo_MIRAI_Base_May20_2019.p",
        "--transformer_snapshot", "snapshots/mgh_mammo_cancer_MIRAI_Transformer_Jan13_2020.p",
        "--dataset", "csv_mammo_risk_all_full_future",
        "--img_mean", "7047.99",
        "--img_size", "1664", "2048",
        "--img_std", "12005.5",
        "--batch_size", "1",
        "--num_workers", "4",
        "--test",
    ]

    # Put metadata_path last so our generated chunk CSV is used.
    sys.argv = (
        [sys.argv[0]]
        + default_mirai_args
        + mirai_unknown_args
        + ["--metadata_path", str(metadata_csv)]
    )

    args = parsing.parse_args()

    return args


# ============================================================
# Embedding extraction
# ============================================================

def unwrap_model(model):
    if isinstance(model, dict):
        model = model["model"]

    if isinstance(model, torch.nn.DataParallel):
        model = model.module

    return model


def as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)

    return [value]


def split_patient_exam_id(patient_exam_id):
    """
    Mirai internally uses patient_id + '\\t' + exam_id as exam id.
    """
    patient_exam_id = str(patient_exam_id)

    if "\t" in patient_exam_id:
        patient_id, exam_id = patient_exam_id.split("\t", 1)
    else:
        patient_id, exam_id = "", patient_exam_id

    return patient_id, exam_id


def extract_batch_embeddings(core_model, x, batch):
    """
    Returns:
      base_view_embeddings:        B x 4 x D0
      transformer_view_embeddings: B x 4 x D
      exam_embeddings:             B x D
      risk_predictions:            B x 5
    """

    # x shape from Mirai loader: B x C x N x H x W
    B, C, N, H, W = x.size()

    # Same logic as MiraiFull.forward:
    # flatten B x N views into B*N images for image encoder.
    x_flat = (
        x.transpose(1, 2)
        .contiguous()
        .view(B * N, C, H, W)
    )

    _, base_hidden, _ = core_model.image_encoder(
        x_flat,
        risk_factors=None,
        batch=batch,
    )

    base_hidden = base_hidden.view(B, N, -1)
    base_hidden = base_hidden[:, :, :core_model.image_repr_dim]

    # Same as core_model.transformer(base_hidden, ...)
    logit, transformer_hidden, _ = core_model.transformer(
        base_hidden,
        risk_factors=None,
        batch=batch,
    )

    # Get the pooled exam-level hidden vector used right before risk prediction.
    img_like_hidden = transformer_hidden.transpose(1, 2).unsqueeze(-1)
    _, exam_hidden = core_model.transformer.aggregate_and_classify(
        img_like_hidden,
        risk_factors=None,
    )

    risk_predictions = torch.sigmoid(logit)

    return (
        base_hidden.detach().cpu().numpy(),
        transformer_hidden.detach().cpu().numpy(),
        exam_hidden.detach().cpu().numpy(),
        risk_predictions.detach().cpu().numpy(),
    )


def main():
    print(0)
    custom_args, mirai_unknown_args = parse_custom_args()

    custom_args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata_csv, chunk_tag = make_chunk_metadata(custom_args)
    args = build_mirai_args(metadata_csv, mirai_unknown_args)
    args.cuda = True
    args.device = "cuda"

    print("\nLoading Mirai transforms...")
    transformers = transformer_factory.get_transformers(
        args.image_transformers,
        args.tensor_transformers,
        args,
    )

    test_transformers = transformer_factory.get_transformers(
        args.test_image_transformers,
        args.test_tensor_transformers,
        args,
    )

    print("\nLoading Mirai dataset...")
    _, _, test_data = dataset_factory.get_dataset(
        args,
        transformers,
        test_transformers,
    )

    print(f"Loaded test exams: {len(test_data)}")

    print("\nLoading Mirai model...")
    model = model_factory.get_model(args)
    model = unwrap_model(model)
    model = model.to(args.device)
    model.eval()

    data_loader = DataLoader(
        test_data,
        batch_size=args.batch_size // args.batch_splits,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=ignore_None_collate,
        pin_memory=args.cuda,
        drop_last=False,
    )

    patient_ids = []
    exam_ids = []
    patient_exam_ids = []
    paths_joined = []

    base_view_embeddings = []
    transformer_view_embeddings = []
    exam_embeddings = []
    risk_predictions = []

    print("\nExtracting embeddings...")

    with torch.no_grad():
        for batch in tqdm(data_loader):
            if batch is None:
                continue
            
            x, y, risk_factors, batch = prepare_batch(batch, args)

            (
                base_emb,
                trans_emb,
                exam_emb,
                risk_pred,
            ) = extract_batch_embeddings(model, x, batch)

            batch_exam_ids = as_list(batch["exam"])
            batch_paths = as_list(batch["path"])

            for peid, pth in zip(batch_exam_ids, batch_paths):
                patient_id, exam_id = split_patient_exam_id(peid)

                patient_exam_ids.append(str(peid))
                patient_ids.append(patient_id)
                exam_ids.append(exam_id)
                paths_joined.append(str(pth))

            base_view_embeddings.append(base_emb)
            transformer_view_embeddings.append(trans_emb)
            exam_embeddings.append(exam_emb)
            risk_predictions.append(risk_pred)
            np.save("./mirai_embeddings_c2/"+batch['exam'][0].replace("\t", "_")+".npy", exam_emb)

    base_view_embeddings = np.concatenate(base_view_embeddings, axis=0)
    transformer_view_embeddings = np.concatenate(transformer_view_embeddings, axis=0)
    exam_embeddings = np.concatenate(exam_embeddings, axis=0)
    risk_predictions = np.concatenate(risk_predictions, axis=0)

    if custom_args.save_float16:
        base_view_embeddings = base_view_embeddings.astype(np.float16)
        transformer_view_embeddings = transformer_view_embeddings.astype(np.float16)
        exam_embeddings = exam_embeddings.astype(np.float16)
        risk_predictions = risk_predictions.astype(np.float16)
    else:
        base_view_embeddings = base_view_embeddings.astype(np.float32)
        transformer_view_embeddings = transformer_view_embeddings.astype(np.float32)
        exam_embeddings = exam_embeddings.astype(np.float32)
        risk_predictions = risk_predictions.astype(np.float32)

    assert len(patient_exam_ids) == exam_embeddings.shape[0]

    out_npz = custom_args.output_dir / f"mirai_embeddings_{chunk_tag}.npz"
    out_csv = custom_args.output_dir / f"mirai_embeddings_metadata_{chunk_tag}.csv"

    np.savez_compressed(
        out_npz,
        patient_ids=np.array(patient_ids),
        exam_ids=np.array(exam_ids),
        patient_exam_ids=np.array(patient_exam_ids),
        paths_joined=np.array(paths_joined),

        # Main downstream embedding: one vector per exam.
        exam_embeddings=exam_embeddings,

        # Four view-aware vectors per exam.
        transformer_view_embeddings=transformer_view_embeddings,

        # Four image-encoder vectors per exam, before transformer.
        base_view_embeddings=base_view_embeddings,

        # Raw Mirai sigmoid outputs, not calibrated.
        risk_predictions=risk_predictions,

        # Mirai dataset order for the 4 views.
        view_order=np.array(["R_CC", "R_MLO", "L_CC", "L_MLO"]),
    )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "embedding_index",
            "patient_id",
            "exam_id",
            "patient_exam_id",
            "view_order",
            "p_1_year",
            "p_2_year",
            "p_3_year",
            "p_4_year",
            "p_5_year",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, (pid, eid, peid) in enumerate(
            zip(patient_ids, exam_ids, patient_exam_ids)
        ):
            pred = risk_predictions[i]

            writer.writerow({
                "embedding_index": i,
                "patient_id": pid,
                "exam_id": eid,
                "patient_exam_id": peid,
                "view_order": "R_CC;R_MLO;L_CC;L_MLO",
                "p_1_year": float(pred[0]),
                "p_2_year": float(pred[1]),
                "p_3_year": float(pred[2]),
                "p_4_year": float(pred[3]),
                "p_5_year": float(pred[4]),
            })

    print("\n============================================================")
    print(f"Saved embeddings NPZ:  {out_npz.resolve()}")
    print(f"Saved metadata CSV:    {out_csv.resolve()}")
    print(f"Exam embeddings:       {exam_embeddings.shape}")
    print(f"Transformer view emb:  {transformer_view_embeddings.shape}")
    print(f"Base view emb:         {base_view_embeddings.shape}")
    print(f"Risk predictions:      {risk_predictions.shape}")
    print("View order:            R_CC, R_MLO, L_CC, L_MLO")
    print("============================================================")


if __name__ == "__main__":
    main()
