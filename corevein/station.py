"""岩心实验室取样封存台。

接收薄片推算出的矿脉占比与模型代号，结合每个钻孔的**保管封条锁**状态与
**化验炉空余槽位**，对同一件送检岩心给出处置：

* 占比 < 送检线：``ARCHIVED`` 归档留存；
* 占比 >= 送检线且钻孔未锁、炉位有空：``APPROVED`` 准予取样（并预留一个炉槽）；
* 占比达标但目标钻孔封条已锁：``HELD_SEAL`` 立即暂扣该孔；
* 占比达标但化验炉槽位排满：``HELD_FURNACE`` 立即暂扣该孔；
* 目标孔受阻时，:meth:`SamplingStation.submit_with_routing` 会在相邻/已登记
  钻孔中寻找“未锁且有空炉位”的钻孔正常获批（隔壁孔路线）。

**凭证只读**：每次分析都签发一张内容冻结的 :class:`Certificate`
（frozen dataclass + 哈希链），记录当时的占比、模型代号、结论与意见；
同一件岩心后续占比升线/加锁/炉满只会追加新凭证、刷新活动视图，老凭证
永远定格在签发当时，任何赋值篡改都会抛
:class:`CertificateImmutableError`。
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Iterable

from .config import VEIN_THRESHOLD, MODEL_CODE

__all__ = [
    "Decision",
    "DECISION_OPINIONS",
    "Certificate",
    "CoreView",
    "Borehole",
    "AuditEvent",
    "RoutingResult",
    "SamplingStation",
    "StationError",
    "UnknownBoreholeError",
    "UnknownCoreError",
    "CertificateImmutableError",
]


class StationError(RuntimeError):
    """取样封存台业务异常基类。"""


class UnknownBoreholeError(StationError):
    """引用了未登记的钻孔。"""


class UnknownCoreError(StationError):
    """查询了从未送检的岩心。"""


class CertificateImmutableError(AttributeError):
    """试图修改已冻结的老取样凭证。"""


class Decision(str, Enum):
    ARCHIVED = "archived"                # 归档
    APPROVED = "approved"                # 准予取样
    HELD_SEAL = "held_seal"              # 暂扣：钻孔封条锁
    HELD_FURNACE = "held_furnace"        # 暂扣：化验炉排满

    @property
    def label_cn(self) -> str:
        return DECISION_LABELS[self]


DECISION_LABELS: dict[Decision, str] = {
    Decision.ARCHIVED: "归档",
    Decision.APPROVED: "准予取样",
    Decision.HELD_SEAL: "暂扣-封条锁",
    Decision.HELD_FURNACE: "暂扣-炉位排满",
}

DECISION_OPINIONS: dict[Decision, str] = {
    Decision.ARCHIVED: "矿脉占比未达送检线，岩心归档留存，暂不安排取样。",
    Decision.APPROVED: "矿脉占比已升过送检线，钻孔保管封条未锁且化验炉有空槽，准予取样。",
    Decision.HELD_SEAL: "矿脉占比已达标，但该钻孔保管封条加锁，立即暂扣该孔取样，待解封后复核。",
    Decision.HELD_FURNACE: "矿脉占比已达标，但化验炉空余槽位为零（排满），立即暂扣该孔取样，待炉位释放后复核。",
}


def _utc_now_iso(clock: Callable[[], datetime] | None) -> str:
    if clock is not None:
        dt = clock()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Certificate:
    """一张只读取样凭证（定格签发当时的占比与意见，哈希链防篡改）。

    ``frozen=True`` 使任何字段赋值都抛 ``dataclasses.FrozenInstanceError``
    （它是 :class:`AttributeError` 的子类），即“老凭证只读”的硬保证。
    """

    cert_id: str
    core_id: str
    borehole_id: str
    vein_ratio: float
    model_code: str
    threshold: float
    decision: Decision
    opinion: str
    sequence: int
    issued_at: str
    routed_from: str | None = None
    prev_hash: str = ""
    hash: str = ""

    def payload(self) -> dict:
        return {
            "cert_id": self.cert_id,
            "core_id": self.core_id,
            "borehole_id": self.borehole_id,
            "vein_ratio": self.vein_ratio,
            "model_code": self.model_code,
            "threshold": self.threshold,
            "decision": self.decision.value,
            "opinion": self.opinion,
            "sequence": self.sequence,
            "issued_at": self.issued_at,
            "routed_from": self.routed_from,
            "prev_hash": self.prev_hash,
        }

    def compute_hash(self) -> str:
        body = json.dumps(self.payload(), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        d = self.payload()
        d["hash"] = self.hash
        d["decision_label"] = self.decision.label_cn
        return d


@dataclass
class Borehole:
    """一个钻孔的保管封条锁与配套化验炉槽位。"""

    borehole_id: str
    seal_locked: bool = False
    furnace_capacity: int = 4
    furnace_used: int = 0
    neighbors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.furnace_capacity < 0 or self.furnace_used < 0:
            raise ValueError("炉位计数不能为负")
        self.furnace_used = min(self.furnace_used, self.furnace_capacity)

    @property
    def furnace_free(self) -> int:
        return max(0, self.furnace_capacity - self.furnace_used)

    @property
    def is_available(self) -> bool:
        return (not self.seal_locked) and self.furnace_free > 0

    def lock_seal(self) -> None:
        self.seal_locked = True

    def unlock_seal(self) -> None:
        self.seal_locked = False

    def occupy_furnace_slot(self) -> bool:
        if self.furnace_free <= 0:
            return False
        self.furnace_used += 1
        return True

    def release_furnace_slot(self) -> None:
        self.furnace_used = max(0, self.furnace_used - 1)

    def fill_furnace(self) -> None:
        """把化验炉槽位全部占满（模拟排满）。"""
        self.furnace_used = self.furnace_capacity


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    at: str
    action: str
    detail: dict


@dataclass(frozen=True)
class CoreView:
    """一件送检岩心的活动视图快照（每次查询由凭证台账重建，绝不缓存旧结论）。"""

    core_id: str
    borehole_id: str
    latest_cert_id: str | None
    latest_sequence: int
    vein_ratio: float | None
    model_code: str | None
    decision: Decision | None
    opinion: str | None
    certificate_count: int
    history: tuple[dict, ...]


@dataclass
class RoutingResult:
    cert: Certificate
    target_borehole_id: str
    routed: bool
    candidates: list[str]


class SamplingStation:
    """取样封存台：登记钻孔、接收分析结果、签发只读凭证、路由处置。"""

    def __init__(self, threshold: float = VEIN_THRESHOLD,
                 clock: Callable[[], datetime] | None = None,
                 registered_models: Iterable[str] | None = None) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("送检线必须在 [0,1]")
        self.threshold = float(threshold)
        self._clock = clock
        self._lock = threading.RLock()
        self.boreholes: dict[str, Borehole] = {}
        self.certificates: list[Certificate] = []
        self.audit: list[AuditEvent] = []
        self._cert_index: dict[str, Certificate] = {}
        self._core_certs: dict[str, list[str]] = {}
        self._audit_seq = 0
        self._cert_seq = 0
        self.registered_models: set[str] = set(registered_models or [MODEL_CODE])

    # ------------------------------------------------------------- registration
    def register_borehole(self, borehole_id: str, *, seal_locked: bool = False,
                          furnace_capacity: int = 4, furnace_used: int = 0,
                          neighbors: Iterable[str] | None = None) -> Borehole:
        with self._lock:
            if borehole_id in self.boreholes:
                raise StationError(f"钻孔 {borehole_id} 已登记")
            bh = Borehole(borehole_id=borehole_id, seal_locked=seal_locked,
                          furnace_capacity=furnace_capacity, furnace_used=furnace_used,
                          neighbors=list(neighbors or []))
            self.boreholes[borehole_id] = bh
            self._audit("register_borehole", {"borehole": borehole_id,
                                              "seal_locked": seal_locked,
                                              "furnace_capacity": furnace_capacity})
            return bh

    def set_seal_lock(self, borehole_id: str, locked: bool) -> Borehole:
        bh = self._require_borehole(borehole_id)
        with self._lock:
            bh.seal_locked = bool(locked)
            self._audit("set_seal_lock", {"borehole": borehole_id, "seal_locked": locked})
        return bh

    def occupy_furnace_slot(self, borehole_id: str) -> bool:
        bh = self._require_borehole(borehole_id)
        with self._lock:
            ok = bh.occupy_furnace_slot()
            self._audit("occupy_furnace_slot", {"borehole": borehole_id, "ok": ok,
                                                "free": bh.furnace_free})
            return ok

    def release_furnace_slot(self, borehole_id: str) -> None:
        bh = self._require_borehole(borehole_id)
        with self._lock:
            bh.release_furnace_slot()
            self._audit("release_furnace_slot", {"borehole": borehole_id,
                                                 "free": bh.furnace_free})

    def fill_furnace(self, borehole_id: str) -> Borehole:
        bh = self._require_borehole(borehole_id)
        with self._lock:
            bh.fill_furnace()
            self._audit("fill_furnace", {"borehole": borehole_id,
                                         "furnace_used": bh.furnace_used})
        return bh

    def register_model(self, model_code: str) -> None:
        self.registered_models.add(model_code)

    # ----------------------------------------------------------------- decision
    def evaluate(self, borehole: Borehole, vein_ratio: float) -> Decision:
        """纯决策函数：占比过线 + 封条 + 炉位三条件。"""
        if vein_ratio < self.threshold:
            return Decision.ARCHIVED
        if borehole.seal_locked:
            return Decision.HELD_SEAL
        if borehole.furnace_free <= 0:
            return Decision.HELD_FURNACE
        return Decision.APPROVED

    def _require_borehole(self, borehole_id: str) -> Borehole:
        bh = self.boreholes.get(borehole_id)
        if bh is None:
            raise UnknownBoreholeError(f"未登记的钻孔: {borehole_id}")
        return bh

    def _audit(self, action: str, detail: dict) -> None:
        self._audit_seq += 1
        self.audit.append(AuditEvent(seq=self._audit_seq, at=_utc_now_iso(self._clock),
                                     action=action, detail=dict(detail)))

    # --------------------------------------------------------------- issuance
    def submit_analysis(self, core_id: str, borehole_id: str, vein_ratio: float,
                        model_code: str = MODEL_CODE, *,
                        reserve_slot: bool = True,
                        routed_from: str | None = None) -> Certificate:
        """接收一次薄片分析结果并签发凭证（同岩心可多次提交，每次留痕）。"""
        if not isinstance(core_id, str) or not core_id:
            raise StationError("core_id 必须是非空字符串")
        if not isinstance(model_code, str) or not model_code.strip():
            raise StationError("model_code 必须是非空字符串")
        ratio = float(vein_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise StationError(f"矿脉占比必须在 [0,1]，got {vein_ratio!r}")
        bh = self._require_borehole(borehole_id)

        with self._lock:
            decision = self.evaluate(bh, ratio)
            reserved = False
            if decision is Decision.APPROVED and reserve_slot:
                reserved = bh.occupy_furnace_slot()
                if not reserved:  # 竞态/边界兜底：槽位刚好被占
                    decision = Decision.HELD_FURNACE

            self._cert_seq += 1
            cert_id = f"CERT-{core_id}-{self._cert_seq:04d}"
            prev_hash = self.certificates[-1].hash if self.certificates else ""
            cert = Certificate(
                cert_id=cert_id,
                core_id=core_id,
                borehole_id=borehole_id,
                vein_ratio=ratio,
                model_code=model_code,
                threshold=self.threshold,
                decision=decision,
                opinion=DECISION_OPINIONS[decision],
                sequence=self._cert_seq,
                issued_at=_utc_now_iso(self._clock),
                routed_from=routed_from,
                prev_hash=prev_hash,
            )
            cert = replace(cert, hash=cert.compute_hash())
            # replace 会绕过自定义 __setattr__? dataclasses.replace 走构造函数，安全。
            self.certificates.append(cert)
            self._cert_index[cert.cert_id] = cert
            self._core_certs.setdefault(core_id, []).append(cert.cert_id)
            self._audit("submit_analysis", {
                "core_id": core_id, "borehole": borehole_id,
                "vein_ratio": ratio, "model_code": model_code,
                "decision": decision.value, "cert_id": cert.cert_id,
                "slot_reserved": reserved, "routed_from": routed_from,
            })
            return cert

    def submit_with_routing(self, core_id: str, preferred_borehole_id: str,
                            vein_ratio: float, model_code: str = MODEL_CODE, *,
                            reserve_slot: bool = True) -> RoutingResult:
        """优先处置目标孔；目标孔因封条/炉位受阻时，路由到可用的隔壁钻孔。

        邻居集合优先取目标孔登记的 ``neighbors``，未配置则按登记顺序找其他孔。
        若所有邻居都不可用，则仍向目标孔签发暂扣凭证（动作准确留痕）。
        """
        preferred = self._require_borehole(preferred_borehole_id)
        decision = self.evaluate(preferred, float(vein_ratio))
        if decision is Decision.APPROVED:
            cert = self.submit_analysis(core_id, preferred_borehole_id, vein_ratio,
                                        model_code, reserve_slot=reserve_slot)
            return RoutingResult(cert=cert, target_borehole_id=preferred_borehole_id,
                                routed=False, candidates=[preferred_borehole_id])

        candidates = list(preferred.neighbors)
        if not candidates:
            candidates = [bid for bid in self.boreholes if bid != preferred_borehole_id]
        available: list[str] = []
        for bid in candidates:
            bh = self.boreholes.get(bid)
            if bh is not None and bh.is_available:
                available.append(bid)

        if available:
            target = available[0]
            cert = self.submit_analysis(core_id, target, vein_ratio, model_code,
                                        reserve_slot=reserve_slot,
                                        routed_from=preferred_borehole_id)
            with self._lock:
                self._audit("route_to_neighbor", {
                    "core_id": core_id, "from": preferred_borehole_id,
                    "to": target, "reason": decision.value, "cert_id": cert.cert_id})
            return RoutingResult(cert=cert, target_borehole_id=target,
                                routed=True, candidates=available)

        cert = self.submit_analysis(core_id, preferred_borehole_id, vein_ratio,
                                    model_code, reserve_slot=reserve_slot)
        return RoutingResult(cert=cert, target_borehole_id=preferred_borehole_id,
                            routed=False, candidates=[])

    # ----------------------------------------------------------------- reads
    def get_certificate(self, cert_id: str) -> Certificate:
        cert = self._cert_index.get(cert_id)
        if cert is None:
            raise KeyError(f"凭证不存在: {cert_id}")
        return cert

    def certificates_for_core(self, core_id: str) -> tuple[Certificate, ...]:
        ids = self._core_certs.get(core_id)
        if ids is None:
            raise UnknownCoreError(f"岩心从未送检: {core_id}")
        return tuple(self._cert_index[cid] for cid in ids)

    def latest_certificate(self, core_id: str) -> Certificate:
        certs = self.certificates_for_core(core_id)
        return certs[-1]

    def case_snapshot(self, core_id: str) -> CoreView:
        """从凭证台账重建活动视图（无缓存，占比升线后立即反映最新结论）。"""
        certs = self.certificates_for_core(core_id)
        latest = certs[-1]
        return CoreView(
            core_id=core_id,
            borehole_id=latest.borehole_id,
            latest_cert_id=latest.cert_id,
            latest_sequence=latest.sequence,
            vein_ratio=latest.vein_ratio,
            model_code=latest.model_code,
            decision=latest.decision,
            opinion=latest.opinion,
            certificate_count=len(certs),
            history=tuple(c.to_dict() for c in certs),
        )

    def verify_ledger(self) -> bool:
        """校验凭证哈希链与每张凭证的内容哈希（老凭证只读/防篡改的实证）。"""
        prev = ""
        for cert in self.certificates:
            if cert.prev_hash != prev:
                return False
            if cert.hash != cert.compute_hash():
                return False
            prev = cert.hash
        return True

    def audit_trail(self) -> tuple[AuditEvent, ...]:
        return tuple(self.audit)

    # ------------------------------------------------------------- immutable
    @staticmethod
    def assert_certificate_readonly(cert: Certificate) -> None:
        """显式验证凭证只读：正常赋值必须抛 ``AttributeError``。"""
        try:
            cert.vein_ratio = -1.0  # type: ignore[misc]
        except AttributeError:
            return
        raise CertificateImmutableError(f"凭证 {cert.cert_id} 竟可被修改！")
