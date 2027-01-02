"""So do va bo xuong dung chung cua moi nhan vat: lay nguyen khung.py cua hoang_hiep (xuong Manny + xuong phu), nen moi dong tac trong dong_tac_chung deu dien duoc."""
import os as _os
_hh = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "hoang_hiep"); _f, __file__ = __file__, _os.path.abspath(_os.path.join(_hh, "khung.py"))
exec(compile(open(__file__, encoding="utf8").read(), __file__, "exec")); __file__ = _f
