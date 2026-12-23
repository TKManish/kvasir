import pytest

from kvasir.engine.block_pool import BlockPool, chain_hashes


def test_chain_hashes_only_cover_full_blocks():
    assert len(chain_hashes(list(range(10)), 4)) == 2
    assert chain_hashes(list(range(3)), 4) == []


def test_chain_hash_depends_on_everything_before_it():
    a = chain_hashes([1, 2, 3, 4, 5, 6, 7, 8], 4)
    b = chain_hashes([9, 2, 3, 4, 5, 6, 7, 8], 4)
    assert a[0] != b[0]
    assert a[1] != b[1]
    assert chain_hashes([1, 2, 3, 4], 4)[0] == a[0]


def test_allocate_until_empty_then_fail():
    pool = BlockPool(3, 4)
    blocks = [pool.allocate() for _ in range(3)]
    assert sorted(blocks) == [0, 1, 2]
    assert pool.num_available == 0
    with pytest.raises(RuntimeError):
        pool.allocate()


def test_released_block_without_hash_goes_back_to_free():
    pool = BlockPool(2, 4)
    block = pool.allocate()
    pool.release([block])
    assert pool.num_available == 2
    assert not pool.evictable


def test_registered_block_stays_cached_and_can_be_matched():
    pool = BlockPool(4, 2)
    hashes = chain_hashes([1, 2, 3, 4], 2)
    first, second = pool.allocate(), pool.allocate()
    pool.register(first, hashes[0])
    pool.register(second, hashes[1])
    pool.release([first, second])
    assert pool.num_available == 4
    matched = pool.match_prefix(hashes)
    assert matched == [first, second]
    assert pool.refs[first] == 1
    assert pool.num_available == 2


def test_match_stops_at_first_miss():
    pool = BlockPool(4, 2)
    hashes = chain_hashes([1, 2, 3, 4], 2)
    block = pool.allocate()
    pool.register(block, hashes[0])
    other = chain_hashes([1, 2, 9, 9], 2)
    assert pool.match_prefix(other) == [block]


def test_shared_block_needs_every_owner_to_release():
    pool = BlockPool(2, 2)
    digest = chain_hashes([1, 2], 2)[0]
    block = pool.allocate()
    pool.register(block, digest)
    assert pool.match_prefix([digest]) == [block]
    pool.release([block])
    assert pool.refs[block] == 1
    assert block not in pool.evictable
    pool.release([block])
    assert block in pool.evictable


def test_eviction_takes_the_least_recently_released_block_first():
    pool = BlockPool(2, 2)
    h1, h2 = chain_hashes([1, 2], 2)[0], chain_hashes([3, 4], 2)[0]
    a, b = pool.allocate(), pool.allocate()
    pool.register(a, h1)
    pool.register(b, h2)
    pool.release([a])
    pool.release([b])
    taken = pool.allocate()
    assert taken == a
    assert pool.match_prefix([h1]) == []
    assert pool.match_prefix([h2]) == [b]


def test_registering_the_same_content_twice_keeps_the_first_block():
    pool = BlockPool(3, 2)
    digest = chain_hashes([1, 2], 2)[0]
    a, b = pool.allocate(), pool.allocate()
    pool.register(a, digest)
    pool.register(b, digest)
    assert pool.cached[digest] == a
    assert pool.hash_of[b] is None


def test_releasing_a_free_block_is_an_error():
    pool = BlockPool(2, 2)
    with pytest.raises(ValueError):
        pool.release([0])
