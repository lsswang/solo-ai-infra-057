"""准入二：取样封存台决策、占比升线、封条/炉位动作、路由与只读老凭证。"""

from dataclasses import FrozenInstanceError

import pytest

from corevein.config import MODEL_CODE, VEIN_THRESHOLD
from corevein.station import (
    CertificateImmutableError,
    Decision,
    SamplingStation,
    StationError,
    UnknownBoreholeError,
    UnknownCoreError,
)


@pytest.fixture()
def station():
    st = SamplingStation(threshold=VEIN_THRESHOLD)
    st.register_borehole("ZK-01", furnace_capacity=2,
                          neighbors=["ZK-02"])
    st.register_borehole("ZK-02", furnace_capacity=2)
    return st


def test_decision_truth_table(station):
    bh = station.boreholes["ZK-01"]
    assert station.evaluate(bh, 0.05) is Decision.ARCHIVED
    assert station.evaluate(bh, VEIN_THRESHOLD) is Decision.APPROVED  # 过线含等号
    bh.lock_seal()
    assert station.evaluate(bh, 0.9) is Decision.HELD_SEAL
    bh.unlock_seal()
    bh.fill_furnace()
    assert station.evaluate(bh, 0.9) is Decision.HELD_FURNACE
    bh.release_furnace_slot()
    assert station.evaluate(bh, 0.9) is Decision.APPROVED


def test_ratio_crossing_line_updates_live_view_but_old_cert_frozen(station):
    c1 = station.submit_analysis("CORE-057", "ZK-01", 0.12, MODEL_CODE)
    assert c1.decision is Decision.ARCHIVED
    assert c1.vein_ratio == 0.12 and "归档" in c1.opinion
    old_view = station.case_snapshot("CORE-057")
    assert old_view.decision is Decision.ARCHIVED

    c2 = station.submit_analysis("CORE-057", "ZK-01", 0.42, MODEL_CODE)
    assert c2.decision is Decision.APPROVED
    live = station.case_snapshot("CORE-057")
    assert live.decision is Decision.APPROVED
    assert live.vein_ratio == 0.42 and live.latest_cert_id == c2.cert_id
    # 旧视图快照本身定格
    assert old_view.decision is Decision.ARCHIVED and old_view.vein_ratio == 0.12
    # 老凭证永远定格当时占比与意见
    assert c1.vein_ratio == 0.12 and c1.decision is Decision.ARCHIVED
    assert c1.opinion == c1.payload()["opinion"]


def test_old_certificate_is_readonly(station):
    c1 = station.submit_analysis("CORE-X", "ZK-01", 0.10, MODEL_CODE)
    with pytest.raises((FrozenInstanceError, AttributeError,
                        CertificateImmutableError)):
        c1.vein_ratio = 0.99
    with pytest.raises(AttributeError):
        c1.opinion = "篡改意见"
    # 台账哈希链完整
    assert station.verify_ledger()


def test_seal_lock_and_furnace_full_hold_target_hole(station):
    c_lock = station.submit_analysis("CORE-057", "ZK-01", 0.42, MODEL_CODE)
    assert c_lock.decision is Decision.APPROVED
    assert station.boreholes["ZK-01"].furnace_used == 1  # 获批预留槽位

    station.set_seal_lock("ZK-01", True)
    c_hold_seal = station.submit_analysis("CORE-057", "ZK-01", 0.42, MODEL_CODE)
    assert c_hold_seal.decision is Decision.HELD_SEAL
    assert station.boreholes["ZK-01"].furnace_used == 1  # 暂扣不占槽

    station.set_seal_lock("ZK-01", False)
    station.fill_furnace("ZK-01")  # 容量2，已用1 -> 补满
    assert station.boreholes["ZK-01"].furnace_free == 0
    c_hold_furn = station.submit_analysis("CORE-057", "ZK-01", 0.42, MODEL_CODE)
    assert c_hold_furn.decision is Decision.HELD_FURNACE


def test_neighbor_unlocked_with_slots_gets_approved(station):
    station.fill_furnace("ZK-01")  # 目标孔炉满
    result = station.submit_with_routing("CORE-057", "ZK-01", 0.42, MODEL_CODE)
    assert result.routed is True
    assert result.target_borehole_id == "ZK-02"
    assert result.cert.decision is Decision.APPROVED
    assert result.cert.borehole_id == "ZK-02"
    assert result.cert.routed_from == "ZK-01"
    assert station.boreholes["ZK-02"].furnace_used == 1
    assert station.verify_ledger()


def test_routing_when_preferred_healthy_is_direct(station):
    result = station.submit_with_routing("CORE-A", "ZK-01", 0.5, MODEL_CODE)
    assert result.routed is False
    assert result.target_borehole_id == "ZK-01"
    assert result.cert.decision is Decision.APPROVED


def test_routing_with_no_available_neighbor_holds_preferred(station):
    station.set_seal_lock("ZK-02", True)
    station.fill_furnace("ZK-01")
    result = station.submit_with_routing("CORE-B", "ZK-01", 0.5, MODEL_CODE)
    assert result.routed is False
    assert result.cert.decision is Decision.HELD_FURNACE
    assert result.cert.borehole_id == "ZK-01"


def test_unknown_borehole_and_core_and_bad_ratio(station):
    with pytest.raises(UnknownBoreholeError):
        station.submit_analysis("C", "ZK-NOPE", 0.5, MODEL_CODE)
    with pytest.raises(UnknownCoreError):
        station.case_snapshot("NEVER-SUBMITTED")
    with pytest.raises(StationError):
        station.submit_analysis("C", "ZK-01", 1.5, MODEL_CODE)
    with pytest.raises(StationError):
        station.submit_analysis("C", "ZK-01", 0.5, "")
    with pytest.raises(StationError):
        station.register_borehole("ZK-01")  # 重复登记


def test_certificate_chain_detects_tampering(station):
    station.submit_analysis("C", "ZK-01", 0.1, MODEL_CODE)
    c2 = station.submit_analysis("C", "ZK-01", 0.8, MODEL_CODE)
    assert station.verify_ledger()
    # 直接篡改台账中的凭证哈希（模拟外部破坏），链校验应失败
    object.__setattr__(c2, "hash", "deadbeef")  # frozen 下用 object 绕过
    assert station.verify_ledger() is False


def test_audit_trail_records_actions(station):
    station.set_seal_lock("ZK-01", True)
    station.occupy_furnace_slot("ZK-02")
    actions = [e.action for e in station.audit_trail()]
    assert "register_borehole" in actions
    assert "set_seal_lock" in actions
    assert "occupy_furnace_slot" in actions
