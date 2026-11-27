import json
from pathlib import Path
from typing import Any, Literal

import pytest

from src.preprocess import Instance
from src.run_types import AugInfo, DataInfo
from src.video_dataset import (
    DataSetInfo,
    VideoDataset,
    get_data_set,
    load_data_from_json,
)
from src.video_transforms import crop_to_person


@pytest.fixture
def set_info(tmp_path: Path) -> DataSetInfo:
    (tmp_path / "train_labels.json").write_text("[]")
    return DataSetInfo(root=tmp_path, labels=tmp_path, label_suff="labels.json", set_name="train")


@pytest.mark.parametrize("crop", [False, True])
def test_crop_to_person_sets_the_item_transform(set_info: DataSetInfo, crop: bool) -> None:
    augs = AugInfo(strict_size=False)
    data_info = DataInfo(train_augs=augs, test_augs=augs, strict_size=False, crop_to_person=crop)
    dataset, _, _ = get_data_set(set_info, data_info)
    assert dataset.item_transforms is (crop_to_person if crop else None)


_ITEM: dict[str, Any] = {
    "bbox": [0, 0, 4, 4], "frame_end": 10, "frame_start": 0, "instance_id": 0,
    "signer_id": 1, "source": "src", "split": "train", "url": "", "variation_id": 0,
    "video_id": "v1", "label_num": 3, "label_name": "a",
}


@pytest.fixture
def labels_json(tmp_path: Path) -> Path:
    path = tmp_path / "train_labels.json"
    path.write_text(json.dumps([_ITEM]))
    return path


class TestLoadDataFromJson:
    def test_strict_validates_instances(self, labels_json: Path) -> None:
        instances: list[Instance] = load_data_from_json(labels_json, "strict")
        assert instances == [Instance.model_validate(_ITEM)]

    def test_accepting_returns_raw_dicts(self, tmp_path: Path) -> None:
        legacy = {"video_id": "v1", "label_num": 3}  # not a valid Instance
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps([legacy]))
        items: list[dict[str, Any]] = load_data_from_json(path, "accepting")
        assert items == [legacy]

    def test_non_list_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{}")
        with pytest.raises(TypeError, match="not a list"):
            load_data_from_json(path, "strict")


@pytest.mark.parametrize("policy", ["strict", "accepting"])
def test_video_dataset_keeps_dicts_under_either_policy(
    labels_json: Path, policy: Literal["strict", "accepting"]
) -> None:
    info = DataSetInfo(
        root=labels_json.parent, labels=labels_json.parent, label_suff="labels.json",
        set_name="train",
    )
    dataset = VideoDataset(info, load_policy=policy)
    assert [item["video_id"] for item in dataset.data] == ["v1"]
    assert dataset.classes == {3}
