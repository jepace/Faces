#!/bin/sh
# Put facefind in a jail on Tigger (FreeBSD 14). Run as root, one step at a time the first time.
# Not tested on a real FreeBSD box yet: read each step before running it.
set -eu
J=/usr/local/jails/facefind
REL=$(freebsd-version -u | cut -d- -f1-2)           # e.g. 14.1-RELEASE
ARCH=$(uname -m)

# 1. a minimal FreeBSD for the jail
mkdir -p "$J"
fetch -o /tmp/base.txz "https://download.freebsd.org/releases/${ARCH}/${REL}/base.txz"
tar -xpf /tmp/base.txz -C "$J"
cp /etc/resolv.conf /etc/localtime "$J/etc/"
mkdir -p "$J/media" "$J/facefind"

# 2. the jail's view of the world (edit fstab.facefind first: your video and facefind folders)
cp "$(dirname "$0")/fstab.facefind" /etc/fstab.facefind
mkdir -p /etc/jail.conf.d && cp "$(dirname "$0")/jail.conf" /etc/jail.conf.d/facefind.conf
sysrc jail_enable=YES jail_list+=facefind
service jail start facefind

# 3. what facefind needs, inside the jail
pkg -j facefind install -y python312 opencv ffmpeg
# whisper.cpp for transcripts (optional): pkg -j facefind install -y whisper-cpp   (or build it inside)

# 4. facefind's paths as the jail sees them: in /usr/src/Faces/facefind.toml set
#      videos = "/media"
#    (out, models and refs are relative to the config, so they just work)

# 5. run it inside the jail, as its own user, at boot
jexec facefind pw useradd facefind -d /nonexistent -s /usr/sbin/nologin
jexec facefind chown -R facefind /facefind/facefind.toml /facefind/facefind_out /facefind/refs /facefind/models
cp "$(dirname "$0")/../rc.d/facefind" "$J/usr/local/etc/rc.d/facefind"
jexec facefind sysrc facefind_enable=YES facefind_dir=/facefind facefind_user=facefind \
    facefind_python=/usr/local/bin/python3.12 facefind_ui_host=127.0.0.1
jexec facefind service facefind start

# 6. on Tigger itself: stop the facefind that runs outside the jail
#      service facefind stop && sysrc facefind_enable=NO
#    nginx (on Tigger) keeps pointing at 127.0.0.1:8765: no change.
echo "facefind is running in its jail. Check:  jexec facefind service facefind status"
