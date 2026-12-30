from types import SimpleNamespace

from xpcsviewer.gui.state.session_manager import SessionState
from xpcsviewer.xpcs_viewer import XpcsViewer, tab_mapping


def test_saved_active_tab_restores_the_same_tab(qtbot, tmp_path):
    window = XpcsViewer(path=str(tmp_path))
    qtbot.addWidget(window)
    window.toast_manager = SimpleNamespace(show_warning=lambda message: None)
    for saved, name in ((4, "g2"), (11, "metadata"), (12, "g2_stability")):
        session = SessionState(data_path=str(tmp_path), active_tab=saved)
        window.session_manager = SimpleNamespace(
            load_session=lambda s=session: s, get_warnings=list
        )
        window._restore_session()
        assert window.tabWidget.currentIndex() == saved
        assert tab_mapping[saved] == name
