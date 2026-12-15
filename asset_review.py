"""A narrow, auditable rule for explicit physical storage in short alerts."""
import re

POLICY = "media-v1"
# Match a physical medium, not words such as backup, drive, or USB in isolation.
MEDIA = re.compile(
    r"\b(?:(?:back[ -]?up|archive|archival|external|portable|removable|magnetic)"
    r"(?: (?:hard|archive|backup|storage|external|usb|flash|data)){0,2} (?:dis[ck]s?|drives?|tapes?|ssds?|hdds?)"
    r"|(?:usb|thumb|flash|pen)[ -]?(?:flash[ -]?)?(?:drives?|sticks?|disks?)"
    r"|(?:sd|microsd|memory) cards?|(?:back[ -]?up|storage|archival|magnetic) (?:media|cartridges?)"
    r"|(?:lto|dat)[ -]?(?:tapes?|cartridges?)|dvd(?:s|[ -]rom)?|cd[ -]roms?)\b", re.I)
# Multiple assets, remote storage, negation and truncated input need human review.
CONFLICT = re.compile(
    r"\b(?:servers?|laptops?|workstations?|desktops?|computers?|tablets?|phones?|smartphones?|notebooks?"
    r"|mobile devices?|nas|cloud|onedrive|sharepoint|dropbox|virtual|mapped|network drives?|google drive"
    r"|shared drive|file share|share drive|network storage|cloud storage|online storage|remote drive|host machine)\b", re.I)
NEGATIVE = re.compile(
    r"\b(?:no|not|never|without|neither|unaffected|excluded|instead of|ruled out|unrelated|unharmed"
    r"|intact|unconnected|uncompromised|didn.t|wasn.t|isn.t|weren.t)\b", re.I)

def decide(text, raw, truncated=False):
    """Return the final label and a reason. No case IDs, reference labels or P2 inputs."""
    if raw != "Server":
        return raw, "model"
    words = " ".join(text.split())
    if not MEDIA.search(words):
        return raw, "model"
    # Scope negation to the sentence describing storage.
    negated = any(MEDIA.search(part) and NEGATIVE.search(part)
                  for part in re.split(r"[.?!;]", words))
    if truncated or negated or CONFLICT.search(words):
        return raw, "review"
    return "Media", "physical_storage"
