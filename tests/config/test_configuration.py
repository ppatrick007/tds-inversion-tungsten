from okmc_reverse.config.configuration import ClusterSpec, Configuration

def test_totals():
    cfg = Configuration(
        clusters=[ClusterSpec(n=1, count=100, m=0), ClusterSpec(n=5, count=10, m=3)],
        depth_nm=1500.0, area_nm2=60.0 * 60.0,
    )
    assert cfg.total_clusters() == 110
    assert cfg.total_vacancies() == 100 * 1 + 10 * 5

def test_defaults():
    cfg = Configuration(clusters=[ClusterSpec(n=2, count=5)], depth_nm=500.0, area_nm2=3600.0)
    assert cfg.clusters[0].m == 0
    assert cfg.depth_profile == "uniform"
    assert cfg.depth_params == {}
