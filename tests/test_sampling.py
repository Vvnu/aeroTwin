from ml.physics.heat import exact_solution, sample_boundary, sample_initial


def test_boundary_points_lie_on_a_face():
    xyz = sample_boundary(500)[:, :3]
    assert ((xyz == 0) | (xyz == 1)).any(dim=1).all()


def test_boundary_temperature_is_zero():
    assert exact_solution(sample_boundary(500), 0.05).abs().max() < 1e-6


def test_initial_points_are_at_time_zero():
    assert (sample_initial(500)[:, 3] == 0).all()