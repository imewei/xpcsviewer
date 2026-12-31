"""A ``ViewerKernel`` on given files, without a folder or a target list."""

import threading

from xpcsviewer.viewer_kernel import ViewerKernel


def bare_kernel(monkeypatch, xfs):
    vk = ViewerKernel.__new__(ViewerKernel)
    # no target list: every loaded file is exported and none may be overwritten
    vk.target, vk.statusbar, vk._cache_lock = [], None, threading.Lock()
    vk.cache, vk.meta = {xf.fname: xf for xf in xfs}, {}
    monkeypatch.setattr(vk, "get_xf_list", lambda **k: xfs, raising=False)
    return vk
