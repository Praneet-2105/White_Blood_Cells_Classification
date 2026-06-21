#!/usr/bin/env python
import os
import sys

def main():
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'WBC_Classification.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Could not import Django. Install it with: pip install django"
        ) from exc
    execute_from_command_line(sys.argv)

if __name__ == '__main__':
    main()
