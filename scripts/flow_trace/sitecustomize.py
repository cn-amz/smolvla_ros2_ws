import os
if os.environ.get('SMOLVLA_TRACE_DIR'):
    from trace_hooks import install
    install()
