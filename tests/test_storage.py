import pytest

from app.services.storage import LocalStorage


def test_save_read_delete(tmp_path):
    storage = LocalStorage(tmp_path)
    storage.save("documents/abc.pdf", b"data")
    assert storage.exists("documents/abc.pdf")
    assert storage.read("documents/abc.pdf") == b"data"
    storage.delete("documents/abc.pdf")
    assert not storage.exists("documents/abc.pdf")


def test_delete_missing_file_is_not_an_error(tmp_path):
    LocalStorage(tmp_path).delete("documents/none.pdf")


def test_key_cannot_escape_the_storage_folder(tmp_path):
    storage = LocalStorage(tmp_path / "storage")
    with pytest.raises(ValueError):
        storage.save("../outside.pdf", b"x")


def test_iter_chunks_streams_file_in_bounded_pieces(tmp_path):
    storage = LocalStorage(tmp_path)
    payload = b"0123456789" * 10
    storage.save("documents/stream.pdf", payload)

    chunks = list(storage.iter_chunks("documents/stream.pdf", chunk_size=16))
    assert len(chunks) > 1
    assert all(len(c) <= 16 for c in chunks)
    assert b"".join(chunks) == payload
    assert storage.size("documents/stream.pdf") == len(payload)
