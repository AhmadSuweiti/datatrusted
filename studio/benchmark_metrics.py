"""Optional process peak RSS for benchmark reports, not an engine memory cap."""
import platform
import sys


def rss_mib(raw, system):
    """Linux ru_maxrss is KiB; Darwin is bytes. Other units unverified."""
    if type(raw) not in (int,float) or raw<0:
        return None
    if system.startswith("linux"):
        return round(raw/1024,1)
    if system=="darwin":
        return round(raw/(1024**2),1)
    return None


def peak_process_rss():
    """Return explicit unavailable where standard resource cannot be used."""
    collector="unavailable"
    value=None
    if sys.platform.startswith("linux") or sys.platform=="darwin":
        try:
            import resource
            value=rss_mib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sys.platform)
            if value is not None:
                collector="getrusage(RUSAGE_SELF).ru_maxrss"
        except (ImportError,OSError,AttributeError):
            pass
    return {"peak_process_rss_mib":value,"rss_collector":collector,
            "rss_scope":"benchmark process including generation",
            "platform":sys.platform,"architecture":platform.machine()}
