"""Загрузка исходных данных задания с публичного Яндекс Диска."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


DATA = Path(__file__).resolve().parents[1] / "data"
DISK = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
SHA256 = {
    "train.csv.gz": "fa744dbefb700509a3905f1f2f768541f71368846681ffa4083a590fe2b467d8",
    "test.csv.gz": "77a09b9b08742985b896bce4761c7845cccf97dcf5a61f43bca470c36cefde48",
    "sample_submission.csv": "37291996208cacd7c8b7f8f09b74b565c734730b31c10931d0a616ca73adda38",
}


def download(path, expected):
    print(f"Скачиваю {path.name} с Яндекс Диска…", flush=True)
    response = requests.get(API, params={"public_key": DISK, "path": "/" + path.name}, timeout=30)
    response.raise_for_status()
    digest = hashlib.sha256()
    with requests.get(response.json()["href"], stream=True, timeout=90) as stream:
        stream.raise_for_status()
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            try:
                for block in stream.iter_content(1024 * 1024):
                    file.write(block)
                    digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Контрольная сумма {path.name} не совпала.")
                file.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


def ensure_data(directory=DATA):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = directory / name
        if path.is_file():
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise SystemExit(f"Файл {path} отличается от оригинала. Перемести его и повтори запуск.")
            continue
        try:
            download(path, expected)
        except (requests.RequestException, ValueError, KeyError) as error:
            raise SystemExit(
                f"Не удалось скачать {name} ({type(error).__name__}). Повтори запуск или "
                f"скачай файл вручную с {DISK} в {directory}."
            ) from None


if __name__ == "__main__":
    ensure_data()
