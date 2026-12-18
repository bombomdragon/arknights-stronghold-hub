"""本地卫戍协议攻略 RAG 检索与局面建议引擎（纯 Python，零外部依赖）。

索引来源：
1. 仓库根目录 STRATEGY_GUIDE.md（2.8.01 单人规程实战体系、升本曲线与转职表）
2. stronghold_rl_ai/data/covenants.json（盟约激活阈值与变形同构体转职映射）
3. stronghold_rl_ai/data/operators.json（干员阶数、职业、核心/附加盟约）
4. stronghold_rl_ai/data/equipment.json & equipment_effects.json（装备属性与效果）
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAA_ROOT = Path(__file__).resolve().parents[1]
_HUB_ROOT = _MAA_ROOT.parent
_DATA_DIR = _HUB_ROOT / "stronghold_rl_ai" / "data"
_GUIDE_MD = _HUB_ROOT / "STRATEGY_GUIDE.md"

_TOKEN_RE = re.compile(r"[a-z0-9_+#]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    """混合中文双字切片 + 单字 + 英文/数字词元，兼顾精准实体匹配与语义召回。"""
    s = (text or "").lower()
    out: list[str] = []
    for m in _TOKEN_RE.finditer(s):
        tok = m.group(0)
        if tok[0].isascii():
            out.append(tok)
        else:
            if len(tok) <= 2:
                out.append(tok)
            else:
                for i in range(len(tok) - 1):
                    out.append(tok[i : i + 2])
            for ch in tok:
                out.append(ch)
    return out


@dataclass(frozen=True)
class GuideChunk:
    chunk_id: str
    source: str
    title: str
    text: str
    tags: tuple[str, ...] = ()


def _round_tempo_advice(round_num: int | None) -> str | None:
    if round_num is None or round_num <= 0:
        return None
    r = int(round_num)
    if r <= 2:
        return f"R{r}（1本稳血期）：优先拿高性价比清杂/阻挡战力与顺手对子，尽量不乱刷店，把当回合资金花完保满血。"
    if r == 3:
        return "R3（升2本节点）：常规直接升 2 本；若商店有现成 1 阶三合一，可先合精锐嫖 2 阶晋升再于 R4 低费升 2 本。"
    if r in (4, 5):
        return f"R{r}（定型与升3本）：逐步确立 1 个核心大盟约 + 1~2 个高价值小盟约（精准/奥术/灵巧/迅捷），R5 满血可顺势升 3 本。"
    if r in (6, 7):
        return f"R{r}（升4本黄金期）：血量健康可 R6 速 4 本或 R7 稳升 4 本；4 本后重点搜 4 阶主 C 并利用三合一晋升白嫖 5 阶核心。"
    if r == 8:
        return "R8（中期压力关）：务必补足至少 1 名强力医疗（纯烬艾雅法拉/流明/Touch/华法琳等）与稳定前排阻挡，防掉大血。"
    if r in (9, 10, 11):
        return f"R{r}（5/6本成型期）：冲刺 6 核心大盟约 + 2 副盟约双乘区，补强对空与治疗，寻找 5/6 阶终端大核（锏/酒神/烛煌/真言/荒芜拉普兰德等）。"
    return f"R{r}（终局突袭/隐藏核心）：拉满主力装备与变形同构体转职，按首领机制调整站位（保护高台、分散防爆发、破隐与双奶保底）。"


class LocalGuideRAG:
    """轻量本地攻略与静态数据混合检索引擎（BM25 + 实体精确加权）。"""

    def __init__(self, *, hub_root: Path | None = None) -> None:
        self.hub_root = Path(hub_root or _HUB_ROOT)
        self.data_dir = self.hub_root / "stronghold_rl_ai" / "data"
        self.guide_md = self.hub_root / "STRATEGY_GUIDE.md"
        self.chunks: list[GuideChunk] = []
        self._doc_tf: list[dict[str, int]] = []
        self._doc_len: list[int] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0
        self.operators_by_name: dict[str, dict[str, Any]] = {}
        self.covenants_by_name: dict[str, dict[str, Any]] = {}
        self.job_change_map: dict[str, str] = {}
        self._build_index()

    def _add_chunk(self, chunk_id: str, source: str, title: str, text: str, tags: tuple[str, ...] = ()) -> None:
        clean = text.strip()
        if not clean:
            return
        self.chunks.append(GuideChunk(chunk_id=chunk_id, source=source, title=title, text=clean, tags=tags))

    def _build_index(self) -> None:
        # 1. 解析 STRATEGY_GUIDE.md
        if self.guide_md.exists():
            raw = self.guide_md.read_text(encoding="utf-8", errors="ignore")
            cur_h = "总览"
            buf: list[str] = []
            idx = 0

            def flush() -> None:
                nonlocal idx
                body = "\n".join(buf).strip()
                if body:
                    idx += 1
                    self._add_chunk(f"guide-{idx}", "strategy_guide", cur_h, body, tags=(cur_h,))
                buf.clear()

            for line in raw.splitlines():
                st = line.strip()
                if st.startswith("## ") or st.startswith("### "):
                    flush()
                    cur_h = st.lstrip("#").strip()
                elif st.startswith("- ") or re.match(r"^\d+\.\s+", st):
                    if len("\n".join(buf)) > 260:
                        flush()
                    buf.append(st)
                elif st and not st.startswith("# "):
                    buf.append(st)
            flush()

        # 2. 解析 covenants.json
        cov_path = self.data_dir / "covenants.json"
        if cov_path.exists():
            try:
                cdata = json.loads(cov_path.read_text(encoding="utf-8"))
                for c in cdata.get("covenants") or []:
                    nm = str(c.get("name") or "").strip()
                    if not nm:
                        continue
                    self.covenants_by_name[nm] = c
                    btype = "核心大盟约" if c.get("bondType") == "SEASON" else "附加小盟约"
                    act_cnt = c.get("activateCount", "")
                    self._add_chunk(
                        f"cov-{nm}",
                        "covenant",
                        f"盟约 · {nm}",
                        f"{nm}（{btype}，一档激活人数={act_cnt}）",
                        tags=(nm, btype),
                    )
                jmap = cdata.get("jobChangeEquipmentToCovenant") or {}
                if isinstance(jmap, dict):
                    self.job_change_map = {str(k): str(v) for k, v in jmap.items()}
                    by_cov: dict[str, list[str]] = {}
                    for eq_name, cov_name in self.job_change_map.items():
                        by_cov.setdefault(cov_name, []).append(eq_name)
                    for cov_name, eqs in by_cov.items():
                        self._add_chunk(
                            f"job-{cov_name}",
                            "job_change",
                            f"转职户口 · {cov_name}",
                            f"变形同构体 + {' / '.join(eqs)} -> 为携带者追加「{cov_name}」阵营户口。",
                            tags=(cov_name, "变形同构体", "转职", *eqs),
                        )
            except Exception:
                pass

        # 3. 解析 operators.json（按阵营汇总 + 单卡索引）
        op_path = self.data_dir / "operators.json"
        if op_path.exists():
            try:
                odata = json.loads(op_path.read_text(encoding="utf-8"))
                ops = odata.get("operators") if isinstance(odata, dict) else odata
                by_faction: dict[str, list[str]] = {}
                for op in ops or []:
                    if not isinstance(op, dict):
                        continue
                    nm = str(op.get("name") or "").strip()
                    if not nm:
                        continue
                    self.operators_by_name[nm] = op
                    tier = op.get("tier", "?")
                    prof = str(op.get("profession") or "")
                    covs = list(op.get("core_covenants") or op.get("covenants") or [])
                    subs = list(op.get("sub_covenants") or op.get("add_covenants") or [])
                    all_covs = list(dict.fromkeys(covs + subs))
                    for c in all_covs:
                        by_faction.setdefault(c, []).append(f"{nm}({tier}阶{prof})")
                    self._add_chunk(
                        f"op-{nm}",
                        "operator",
                        f"干员 · {nm}",
                        f"{nm}：{tier}阶{prof}，盟约={'/'.join(all_covs) or '无'}",
                        tags=(nm, prof, f"{tier}阶", *all_covs),
                    )
                for fac, members in by_faction.items():
                    if len(members) >= 3:
                        self._add_chunk(
                            f"fac-roster-{fac}",
                            "roster",
                            f"盟约干员池 · {fac}",
                            f"「{fac}」代表干员（共{len(members)}名）：" + "、".join(members[:18]),
                            tags=(fac, "阵容", "干员池"),
                        )
            except Exception:
                pass

        # 4. 解析 equipment_effects.json
        eq_eff_path = self.data_dir / "equipment_effects.json"
        if eq_eff_path.exists():
            try:
                edata = json.loads(eq_eff_path.read_text(encoding="utf-8"))
                for eq_name, eff in (edata.items() if isinstance(edata, dict) else []):
                    nrm = eff.get("normal") if isinstance(eff, dict) else {}
                    elt = eff.get("elite") if isinstance(eff, dict) else {}
                    job = self.job_change_map.get(eq_name)
                    job_txt = f"；配合变形同构体可转职「{job}」" if job else ""
                    self._add_chunk(
                        f"eq-{eq_name}",
                        "equipment",
                        f"装备 · {eq_name}",
                        f"{eq_name}：普通={json.dumps(nrm, ensure_ascii=False)}，精锐={json.dumps(elt, ensure_ascii=False)}{job_txt}",
                        tags=(eq_name, "装备") + ((job,) if job else ()),
                    )
            except Exception:
                pass

        # 5. 构建 BM25 倒排统计
        self._doc_tf.clear()
        self._doc_len.clear()
        self._df.clear()
        total_len = 0
        for ch in self.chunks:
            toks = _tokenize(f"{ch.title} {ch.text} {' '.join(ch.tags)}")
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._doc_tf.append(tf)
            self._doc_len.append(len(toks))
            total_len += len(toks)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = max(1.0, total_len / max(1, len(self.chunks)))

    def diagnose_board(self, board_names: list[str], *, round_num: int | None = None) -> dict[str, Any]:
        """根据当前场上干员列表输出盟约计数、治疗位检查与转职提示。"""
        seen: set[str] = set()
        cov_counts: dict[str, int] = {}
        medics: list[str] = []
        frontline: list[str] = []
        ranged: list[str] = []
        for raw_nm in board_names or []:
            nm = str(raw_nm or "").strip()
            if not nm or nm in seen:
                continue
            seen.add(nm)
            op = self.operators_by_name.get(nm)
            if not op:
                continue
            prof = str(op.get("profession") or "")
            if prof == "医疗":
                medics.append(nm)
            if prof in ("重装", "近卫", "先锋"):
                frontline.append(nm)
            if prof in ("狙击", "术师", "辅助", "医疗"):
                ranged.append(nm)
            covs = list(op.get("core_covenants") or op.get("covenants") or [])
            subs = list(op.get("sub_covenants") or op.get("add_covenants") or [])
            for c in dict.fromkeys(covs + subs):
                cov_counts[c] = cov_counts.get(c, 0) + 1

        ranked = sorted(cov_counts.items(), key=lambda x: (-x[1], x[0]))
        warnings: list[str] = []
        if round_num is not None and int(round_num) >= 7 and not medics:
            warnings.append("当前场上缺少医疗位（R8+ 建议至少 1~2 名强力医疗，如纯烬艾雅法拉/流明/Touch/华法琳）。")
        if round_num is not None and int(round_num) >= 4 and len(frontline) < 2:
            warnings.append("前排地面阻挡位偏少，注意补足近卫/重装防漏怪。")

        top_core = [c for c, cnt in ranked if self.covenants_by_name.get(c, {}).get("bondType") == "SEASON"][:2]
        job_equips = {
            c: [eq for eq, tgt in self.job_change_map.items() if tgt == c]
            for c in top_core
        }
        return {
            "unique_operators": len(seen),
            "covenants": [{"name": c, "count": cnt} for c, cnt in ranked[:8]],
            "medics": medics,
            "frontline_count": len(frontline),
            "ranged_count": len(ranged),
            "warnings": warnings,
            "recommended_job_equips": {k: v for k, v in job_equips.items() if v},
        }

    def query(
        self,
        query: str = "",
        *,
        round_num: int | None = None,
        board_names: list[str] | None = None,
        faction: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        q_parts = [str(query or "").strip()]
        if faction:
            q_parts.append(str(faction).strip())
        full_q = " ".join(p for p in q_parts if p).strip()
        top_k = max(1, min(12, int(top_k or 5)))

        N = max(1, len(self.chunks))
        k1, b = 1.4, 0.75
        q_toks = _tokenize(full_q)
        raw_terms = [t.lower() for t in re.split(r"[\s,，、/+]+", full_q) if len(t.strip()) >= 2]

        scored: list[tuple[float, GuideChunk]] = []
        if full_q:
            for idx, ch in enumerate(self.chunks):
                tf = self._doc_tf[idx]
                dl = self._doc_len[idx]
                score = 0.0
                for tok in q_toks:
                    f = tf.get(tok, 0)
                    if not f:
                        continue
                    df = self._df.get(tok, 1)
                    idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
                    score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
                low_all = f"{ch.title} {ch.text}".lower()
                for term in raw_terms:
                    if term in ch.title.lower():
                        score += 6.0
                    elif term in low_all:
                        score += 2.5
                # 实战手册优先于泛查干员卡片
                if ch.source == "strategy_guide" and score > 0:
                    score *= 1.35
                elif ch.source == "job_change" and score > 0:
                    score *= 1.2
                if score > 0:
                    scored.append((score, ch))
            scored.sort(key=lambda x: -x[0])
        else:
            # 无关键词时返回核心赢法与节奏条款
            for ch in self.chunks:
                if ch.source == "strategy_guide":
                    scored.append((1.0, ch))

        matches = [
            {
                "id": ch.chunk_id,
                "source": ch.source,
                "title": ch.title,
                "score": round(sc, 3),
                "snippet": ch.text,
            }
            for sc, ch in scored[:top_k]
        ]

        tempo = _round_tempo_advice(round_num)
        diag = self.diagnose_board(board_names or [], round_num=round_num) if board_names else None

        brief_lines: list[str] = []
        if tempo:
            brief_lines.append(f"【回合节奏】{tempo}")
        if diag:
            cov_s = ", ".join(f"{x['name']}×{x['count']}" for x in diag["covenants"][:5])
            brief_lines.append(
                f"【阵容体检】去重{diag['unique_operators']}人 | 前排{diag['frontline_count']} / 高台{diag['ranged_count']} / 医疗{len(diag['medics'])} | 盟约: {cov_s or '无'}"
            )
            for w in diag["warnings"]:
                brief_lines.append(f"  ⚠ {w}")
        if matches:
            brief_lines.append("【攻略检索命中】")
            for m in matches:
                brief_lines.append(f"  - [{m['title']}] {m['snippet']}")

        return {
            "ok": True,
            "query": full_q,
            "round_advice": tempo,
            "board_diagnostics": diag,
            "matches": matches,
            "brief_text": "\n".join(brief_lines),
        }


_DEFAULT_RAG: LocalGuideRAG | None = None


def get_guide_rag() -> LocalGuideRAG:
    global _DEFAULT_RAG
    if _DEFAULT_RAG is None:
        _DEFAULT_RAG = LocalGuideRAG()
    return _DEFAULT_RAG


def query_guide(
    query: str = "",
    *,
    round_num: int | None = None,
    board_names: list[str] | None = None,
    faction: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    return get_guide_rag().query(
        query,
        round_num=round_num,
        board_names=board_names,
        faction=faction,
        top_k=top_k,
    )
