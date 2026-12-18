"""测试官方游戏静态数据索引与双态头像白名单安全读取。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_log_visualizer.catalog import LiveCatalog


def test_catalog_loads_official_maps_operators_and_covenants():
    cat = LiveCatalog.load(ROOT)
    assert len(cat.maps) >= 10
    assert "m11" in cat.maps
    assert "m03" in cat.maps
    m11 = cat.maps["m11"]
    assert len(m11["grid_cells"]) == 28
    assert len(m11["left_gates"]) == 4
    assert len(m11["right_gates"]) == 4
    assert len(m11["routes"]) >= 1

    assert len(cat.operators) >= 210
    assert "烈夏" in cat.operators
    assert cat.operators["烈夏"]["tier"] >= 1
    assert "乌萨斯" in cat.operators["烈夏"]["core_covenants"]
    assert cat.operators["烈夏"]["profession"]

    assert "band_weakness" in cat.strategies
    assert cat.strategies["band_weakness"]["name"] == "以己之长"
    assert "盟约之币" in cat.equipment
    assert "乌萨斯" in cat.covenants
    assert cat.covenants["乌萨斯"]["is_core"] is True


def test_avatar_whitelist_normal_elite_and_traversal_block():
    cat = LiveCatalog.load(ROOT)
    assert cat.avatar_coverage["total_operators"] >= 210
    assert cat.avatar_coverage["with_avatar"] >= 210

    normal = cat.read_avatar("烈夏", elite=False)
    assert normal is not None
    raw, mime = normal
    assert mime == "image/png"
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    # 拥有精锐立绘子目录的干员可区分普态与精锐态
    elite_sample = cat.read_avatar("Miss.Christine", elite=True)
    assert elite_sample is not None
    assert elite_sample[0][:8] == b"\x89PNG\r\n\x1a\n"

    # 严格拦截路径穿越与未登记干员名
    assert cat.read_avatar("../web_ui.py") is None
    assert cat.read_avatar("..\\README.md") is None
    assert cat.read_avatar("C:/Windows/win.ini") is None
    assert cat.read_avatar("不存在的干员XYZ") is None
    assert cat.read_avatar("") is None


def test_compute_covenants_deduplicates_units_and_computes_stages():
    cat = LiveCatalog.load(ROOT)
    units = [
        {"name": "烈夏", "elite": True},
        {"name": "烈夏", "elite": False},  # 同名干员不重复计数
        {"name": "真理", "elite": True},
        {"name": "奥尔佳", "elite": False},
        {"name": "赫拉格", "elite": False},
    ]
    covs = cat.compute_covenants(units)
    by_name = {c["name"]: c for c in covs}
    assert "乌萨斯" in by_name
    assert by_name["乌萨斯"]["count"] == 4
    assert by_name["乌萨斯"]["stage"] >= 1
    assert by_name["乌萨斯"]["is_core"] is True
