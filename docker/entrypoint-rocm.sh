#!/bin/sh
set -e

# ROCm GPU group bootstrap
# docker --group-add is dropped by gosu, so we must add the GPU device
# group to the snapotter user before the privilege drop happens.
# /dev/kfd (KFD compute) and /dev/dri/renderD* share the same GID on most
# Linux distros; we detect it from /dev/kfd.
if [ "$(id -u)" = "0" ]; then
    KFD_GID=$(stat -c '%g' /dev/kfd 2>/dev/null || echo "")
    if [ -n "$KFD_GID" ] && [ "$KFD_GID" != "0" ]; then
        # Create the group if it doesn't exist in the container yet.
        getent group "$KFD_GID" >/dev/null 2>&1 || \
            groupadd --gid "$KFD_GID" amdgpu 2>/dev/null || true
        GPU_GROUP=$(getent group "$KFD_GID" 2>/dev/null | cut -d: -f1)
        if [ -n "$GPU_GROUP" ]; then
            usermod -a -G "$GPU_GROUP" snapotter 2>/dev/null || true
        fi
    fi
fi

exec /usr/local/bin/entrypoint.sh "$@"
