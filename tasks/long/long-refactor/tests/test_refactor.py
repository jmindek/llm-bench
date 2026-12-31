import api
import auth
import cache
import db
import log
import settings


def test_renamed_and_modules_work():
    assert hasattr(settings, "VERBOSE_MODE")
    assert not hasattr(settings, "DEBUG_FLAG")
    for mod in (auth, cache, api, db, log):
        assert mod.verbose() is True
