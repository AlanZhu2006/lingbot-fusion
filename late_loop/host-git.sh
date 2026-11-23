#!/bin/sh
exec /host-lib/ld-linux-x86-64.so.2 --library-path /host-lib /host-git "$@"
