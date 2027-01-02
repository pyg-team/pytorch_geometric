import os
import os.path as osp
import types
import zipfile
from urllib.error import URLError

import pytest


def make_dataset(raw_dir, cleaned=False):
    from torch_geometric.datasets import TUDataset

    return types.SimpleNamespace(
        name='ENZYMES',
        cleaned=cleaned,
        url=TUDataset.url,
        cleaned_url=TUDataset.cleaned_url,
        raw_dir=str(raw_dir),
    )


def write_zip(path, name='ENZYMES', files=('ENZYMES_A.txt', 'ENZYMES_B.txt')):
    with zipfile.ZipFile(path, 'w') as zf:
        for filename in files:
            zf.writestr(f'{name}/{filename}', '')


def test_tu_dataset_download(tmp_path, monkeypatch):
    r"""The archive server may serve an unverifiable certificate chain
    (https://github.com/pyg-team/pytorch_geometric/issues/10316).
    `download()` uses `download_url`, which does not verify certificates,
    then extracts the downloaded zip with the real `fs.cp`/`fs.ls`/`fs.mv`/
    `fs.rm` code paths.
    """
    from torch_geometric.datasets import TUDataset, tu_dataset

    calls = {'download_url': 0, 'fs_cp': 0}
    expected_url = f'{TUDataset.url}/ENZYMES.zip'

    def fake_download_url(url, folder, log=True, filename=None):
        calls['download_url'] += 1
        assert url == expected_url
        path = osp.join(folder, 'ENZYMES.zip')
        write_zip(path)
        return path

    real_cp = tu_dataset.fs.cp

    def spy_cp(*args, **kwargs):
        calls['fs_cp'] += 1
        return real_cp(*args, **kwargs)

    monkeypatch.setattr(tu_dataset, 'download_url', fake_download_url)
    monkeypatch.setattr(tu_dataset.fs, 'cp', spy_cp)

    dataset = make_dataset(tmp_path)
    TUDataset.download(dataset)

    assert calls['download_url'] == 1
    # One real `fs.cp` call, on the local zip (extraction):
    assert calls['fs_cp'] == 1
    # Extracted files were flattened from `raw_dir/ENZYMES/` into `raw_dir`:
    assert osp.isfile(osp.join(dataset.raw_dir, 'ENZYMES_A.txt'))
    assert osp.isfile(osp.join(dataset.raw_dir, 'ENZYMES_B.txt'))
    # The downloaded zip and the inner `ENZYMES` directory are cleaned up:
    assert sorted(os.listdir(dataset.raw_dir)) == [
        'ENZYMES_A.txt',
        'ENZYMES_B.txt',
    ]


def test_tu_dataset_download_cleaned(tmp_path, monkeypatch):
    r"""`cleaned=True` must download from `cleaned_url` and produce the same
    flattened layout.
    """
    from torch_geometric.datasets import TUDataset, tu_dataset

    calls = {'download_url': 0}
    expected_url = f'{TUDataset.cleaned_url}/ENZYMES.zip'

    def fake_download_url(url, folder, log=True, filename=None):
        calls['download_url'] += 1
        assert url == expected_url
        path = osp.join(folder, 'ENZYMES.zip')
        write_zip(path)
        return path

    monkeypatch.setattr(tu_dataset, 'download_url', fake_download_url)

    dataset = make_dataset(tmp_path, cleaned=True)
    TUDataset.download(dataset)

    assert calls['download_url'] == 1
    assert sorted(os.listdir(dataset.raw_dir)) == [
        'ENZYMES_A.txt',
        'ENZYMES_B.txt',
    ]


def test_tu_dataset_download_error_propagates(tmp_path, monkeypatch):
    r"""Non-certificate download errors (DNS, connectivity, HTTP errors)
    still propagate and leave nothing behind — the unverified download must
    not swallow failures.
    """
    from torch_geometric.datasets import TUDataset, tu_dataset

    def fake_download_url(url, folder, log=True, filename=None):
        raise URLError('connection refused')

    monkeypatch.setattr(tu_dataset, 'download_url', fake_download_url)

    dataset = make_dataset(tmp_path)
    with pytest.raises(URLError, match='connection refused'):
        TUDataset.download(dataset)

    # Nothing left behind that could be mistaken for extracted data:
    assert os.listdir(dataset.raw_dir) == []


def test_tu_dataset_download_corrupt_zip_propagates(tmp_path, monkeypatch):
    r"""A broken/interrupted archive raises `zipfile.BadZipFile` and leaves
    no leftover archive or half-extracted directory behind, so a later
    retry can re-download cleanly.
    """
    from torch_geometric.datasets import TUDataset, tu_dataset

    def fake_download_url(url, folder, log=True, filename=None):
        path = osp.join(folder, 'ENZYMES.zip')
        with open(path, 'wb') as f:
            f.write(b'not a zip file')
        return path

    monkeypatch.setattr(tu_dataset, 'download_url', fake_download_url)

    dataset = make_dataset(tmp_path)
    with pytest.raises(zipfile.BadZipFile):
        TUDataset.download(dataset)

    # No leftover zip or half-extracted `ENZYMES/` directory:
    assert os.listdir(dataset.raw_dir) == []


def test_tu_dataset_download_corrupt_archive_retry_recovers(
        tmp_path, monkeypatch):
    r"""A failed download must not poison retries: `download_url` treats an
    already-existing file as a completed download, so a leftover corrupt
    archive would make every retry fail without any network access.
    """
    from torch_geometric.datasets import TUDataset, tu_dataset

    calls = {'download_url': 0}
    corrupt = {'value': True}

    def fake_download_url(url, folder, log=True, filename=None):
        path = osp.join(folder, 'ENZYMES.zip')
        # `download_url` reuses an existing file as a completed download:
        if osp.exists(path):
            return path
        calls['download_url'] += 1
        if corrupt['value']:
            with open(path, 'wb') as f:
                f.write(b'not a zip file')
        else:
            write_zip(path)
        return path

    monkeypatch.setattr(tu_dataset, 'download_url', fake_download_url)

    # Run 1: the server delivers a corrupt archive -> BadZipFile.
    dataset = make_dataset(tmp_path)
    with pytest.raises(zipfile.BadZipFile):
        TUDataset.download(dataset)

    # Run 2: the server is healthy again. The retry must actually
    # re-download (not reuse the stale zip) and succeed.
    corrupt['value'] = False
    dataset2 = make_dataset(tmp_path)
    TUDataset.download(dataset2)

    assert calls['download_url'] == 2
    assert sorted(os.listdir(dataset2.raw_dir)) == [
        'ENZYMES_A.txt',
        'ENZYMES_B.txt',
    ]
