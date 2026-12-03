# Documentation toolchain

Use Node.js 22+ from this directory:

```sh
npm ci
npm run build
npm run check
```

The dependency is the local archive of **CyDoc 0.2.0**, built from the official
[CyDoc source](https://github.com/MrMybal/CyDoc). It is committed so the manual
does not depend on a machine-specific checkout or an unrelated registry package.
The archive retains CyDoc's MIT license, reader, compiler and packaged guides.
The unrelated showcase demo (`ai/showcase/example/`) and its
`tools/create-example-docs.py` helper are excluded; they are not used to build
this manual. The library version remains 0.2.0.

Edit `manual/en/` first and translate every page into `manual/fr/`, preserving
page IDs and explicit anchors. Increase `revision` and the matching French
`sourceRevision` together when the meaning changes. Keep public assets under
`assets/`. Do not edit generated files under `../Documentation/`.

Both build and check generate the complete export. Distribute that directory
with `Documentation.html`, `DocAI.md` and `DocData/`; readers need no Node.js or
server. Internal notes belong in ignored `internal/`, outside the content roots.
