"""Own segment shapes in the syntax of SegmentTypes.txt."""
import math
import numpy as np
import pytest
from motion import segtypes as ST
from motion.engine import NativeEngine
from motion.functions import SEGMENTS, Segments, corners
from motion.scene import MotorDef, load_function, save_function
from test_motor_profiles import deriv_ok, slide

# the default definitions as the 2022 help prints them (r_segment_type_function_defs)
BODY = {"Cubic": "ybar = 3*xbar^2 - 2*xbar^3;", "Quarter-Sine": "ybar = sin(PI*xbar/2);", "Quarter-Cosine": "ybar = 1-cos(PI*xbar/2);", "3-4-5-Polynomial": "ybar = 10*xbar^3 - 15*xbar^4 + 6*xbar^5;",
        "4-5-6-7-Polynomial": "ybar = 35*xbar^4 - 84*xbar^5 + 70*xbar^6 - 20*xbar^7;", "5-6-7-8-9-Polynomial": "ybar = 126*xbar^5 - 420*xbar^6 + 540*xbar^7 - 315*xbar^8 + 70*xbar^9;", "Cycloidal": "ybar = 1-cos(PI*xbar/2);"}
HELP = "".join(f"'\n'------------- {n} ----------------\n'\nSegmentType(\"{n}\", x, x1, y1, x2, y2)\n\n     xbar = (x-x1)/(x2-x1);\n\n     {b}\n\n     y = y1+(y2-y1)*ybar;\n\n     return y;\n\nendSegmentType\n" for n, b in BODY.items())
HELP += '''SegmentType("Half-Cosine", x, x1, y1, x2, y2)
     xbar = (x-x1)/(x2-x1);
     ybar = cos(PI*xbar);
     y = (y2+y1)/2-((y2-y1)/2)*ybar;
     return y;
endSegmentType
SegmentType("Linear", x, x1, y1, x2, y2)
     slope = (y2-y1)/(x2-x1);
     dy = slope*(x-x1);
     val = y1 + dy;
     return val;
endSegmentType
'''


def test_definitions_of_the_help_equal_the_built_in_shapes():
    d = ST.definitions(HELP); assert set(d) == set(SEGMENTS) - {"Quadratic", "Cycloid (true)"}
    for n in d:
        a, b = (Segments([[1.2, 3.0, n + s], [2.0, -1.0, n + s]], 0.5, 1.0, d, 1e-3) for s in ("", ST.USER))
        for t in np.linspace(0.4, 2.1, 23): assert [b.value(t), b.d1(t), b.d2(t)] == pytest.approx([a.value(t), a.d1(t), a.d2(t)], abs=1e-9)


def test_shape_sees_the_units_of_the_table():
    """A bump of 5 table units on top of the line: 5 mm for a slide, whatever is stored."""
    d = ST.definitions('SegmentType("Bump", X, a, b, c, d)\n return b+(d-b)*(x-a)/(c-a) + 5*SIN(180D*(x-a)/(c-a));\nendSegmentType'); f = Segments([[2.0, .010, "Bump (User)"]], 0, 0, d, 1e-3)
    assert f.value(1) == pytest.approx(.010) and f.value(2) == pytest.approx(.010) and f.value(.5) == pytest.approx(.0025 + .005 * math.sqrt(.5)); deriv_ok(f, [.3, 1.1]); assert corners(Segments([[1, 0, "Bump (User)"], [2, 0, "Linear"]], 0, 0, d, 1.0), 3)


@pytest.mark.parametrize("body,msg", [("return y1+(y2-y1)*xbar2;", "line 3: unknown name 'xbar2'"), ("y = foo(x);\nreturn y;", "line 3: unknown function"), ("y = 2", "';' is missing|no return"), ("y = x\nreturn y;", "line 3: a ';' is missing"), ("while x < 1;", "line 3: only assign"),
    ("y = (x;\nreturn y;", "line 3: .* cannot be read"), ("", "no return"), ("return x; y = 2;", "nothing may follow"), ("return __import__('os');", "line 3")])
def test_errors_name_the_line(body, msg):
    with pytest.raises(ValueError, match=msg): ST.definitions('\' test\nSegmentType("A", x, x1, y1, x2, y2)\n' + body + "\nendSegmentType")


@pytest.mark.parametrize("text,msg", [("x = 2;", "outside"), ('SegmentType("A", x, x1)\nreturn x;\nendSegmentType', "five parameters"), ('SegmentType("A", x, x1, y1, x2, y2)\nreturn x;', "endSegmentType is missing"), ("SegmentType(A, x)", "expected"), (ST.EXAMPLE * 2, "twice")])
def test_errors_of_the_frame(text, msg):
    with pytest.raises(ValueError, match=msg): ST.definitions(text)


def test_shape_must_meet_the_values_of_the_table():
    d = ST.definitions('SegmentType("A", x, x1, y1, x2, y2)\nreturn y1;\nendSegmentType')
    with pytest.raises(ValueError, match="'A' ends at 1 instead of 3"): Segments([[1, 3.0, "A (User)"]], 0, 1.0, d)
    with pytest.raises(ValueError, match="unknown segment type"): Segments([[1, 3.0, "B (User)"]], 0, 1.0, d)


def test_file_and_motor(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTION_SEGMENTS", str(tmp_path / "a" / "SegmentTypes.txt")); assert ST.load() == ""; ST.save(ST.EXAMPLE); d = ST.definitions(ST.load()); assert list(d) == ["My rise"]
    p = dict(rows=[[.5, .1, "My rise (User)"], [1.0, 0.0, "My rise (User)"]], types=d, unit=1e-3, quantity="displacement"); f = str(tmp_path / "f.motionfn"); save_function(f, "travel", "segments", p); k, q = load_function(f, "travel")
    r = NativeEngine().run(slide(MotorDef(k, q)), 1.0, .01); u = np.where(r.t <= .5, r.t, 1 - r.t) / .5; assert np.allclose(r.r[:, r.body("block"), 0] - r.r[0, r.body("block"), 0], .1 * (u - np.sin(2 * np.pi * u) / 2 / np.pi), atol=1e-8)
    a = .1 / .25 * 2 * np.pi * np.sin(4 * np.pi * r.t[1:49]); assert np.allclose(r.motor_effort["s"][1:49], a, atol=1e-5); ST.save(" "); assert not ST.file().exists()
