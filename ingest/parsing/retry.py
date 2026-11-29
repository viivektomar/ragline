import logging
import time

from core.config import MAX_RETRY, TRANSIENT

log = logging.getLogger(__name__)


def with_retry(fn, *args):
    for attempt in range(1, MAX_RETRY + 1):
        try:
            return fn(*args)
        except TRANSIENT as e:
            if attempt == MAX_RETRY:
                raise
            log.warning("%s attempt %d/%d failed: %r, retrying", fn.__name__, attempt, MAX_RETRY, e)
            time.sleep(0.5 * 2**attempt)
