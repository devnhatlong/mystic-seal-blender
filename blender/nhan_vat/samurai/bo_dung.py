"""Bo cong cu dung chung (hoang_hiep/bo_dung.py) chay cho thu muc nay: tex/, parts/, anh/, ref/ nam canh file nay; khung.py cua thu muc nay duoc dung truoc."""
import os as _os, sys as _sys
_o = _os.path.dirname(_os.path.abspath(__file__)); _hh = _os.path.abspath(_os.path.join(_o, "..", "hoang_hiep"))
if _hh not in _sys.path: _sys.path.append(_hh)          # de dung vat_lieu.py, don_danh.py... cua hoang_hiep; file trung ten o thu muc nay thang
exec(compile(open(_os.path.join(_hh, "bo_dung.py"), encoding="utf8").read(), _os.path.join(_hh, "bo_dung.py"), "exec"))
for _d in (TEX, PARTS, ANH): _os.makedirs(_d, exist_ok=True)
