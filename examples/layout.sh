#!/bin/sh
# layout.sh PAGE.png [URL]: POST a page image to the layout endpoint and print the boxes.
curl -sS "${2:-http://127.0.0.1:8080}/v1/layout" -H 'content-type: image/png' --data-binary @"${1:?usage: layout.sh PAGE.png [URL]}"
echo
