"""CrisisMMD v2.0 split loading.

The official split files (crisismmd_datasplit_all.zip) contain one TSV per
task and split, e.g. task_informative_text_img_train.tsv, with columns
event_name, tweet_id, image_id, tweet_text, image, label, label_text,
label_image, label_text_image. Each row is one (tweet, image) pair.
"""
from __future__ import annotations

import glob
import os
import re

import pandas as pd

TASKS = ("informative", "humanitarian", "damage")
SPLITS = ("train", "dev", "test")
EVENTS = (
    "california_wildfires", "hurricane_harvey", "hurricane_irma",
    "hurricane_maria", "iraq_iran_earthquake", "mexico_earthquake",
    "srilanka_floods",
)
EARTHQUAKES = ("iraq_iran_earthquake", "mexico_earthquake")

# Standard 5-class merge used in the CrisisMMD multimodal baselines
# (Ofli et al., 2020): rare humanitarian classes are folded into neighbours.
HUMANITARIAN_MERGE = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^RT\s+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    text = str(text)
    text = RT_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = MENTION_RE.sub("@user", text)
    text = text.replace("&amp;", "&").replace("#", "")
    return SPACE_RE.sub(" ", text).strip()


def find_split_file(split_dir: str, task: str, split: str) -> str:
    pats = [
        f"task_{task}_text_img_{split}.tsv",
        f"task_{task}_text_img_agreed_lab_{split}.tsv",
    ]
    for p in pats:
        hits = glob.glob(os.path.join(split_dir, "**", p), recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError(f"no split file for task={task} split={split} under {split_dir}")


def load_task(split_dir: str, task: str) -> pd.DataFrame:
    """All splits of one task in one frame with a `split` column."""
    frames = []
    for split in SPLITS:
        df = pd.read_csv(find_split_file(split_dir, task, split), sep="\t",
                         dtype=str, quoting=3, keep_default_na=False)
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["task"] = task
    lab = df["label"].str.strip()
    if task == "humanitarian":
        lab = lab.replace(HUMANITARIAN_MERGE)
    df["y_name"] = lab
    df["text_clean"] = df["tweet_text"].map(clean_tweet)
    return df[["task", "split", "event_name", "tweet_id", "image_id",
               "image", "tweet_text", "text_clean", "y_name"]]


def label_map(df: pd.DataFrame) -> dict[str, int]:
    return {n: i for i, n in enumerate(sorted(df["y_name"].unique()))}
