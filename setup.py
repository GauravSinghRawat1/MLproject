## This file builds our whole application as a package itself
## So whenever we want to use my machine learning application we just need to install this package and we can use it.
from setuptools import find_packages,setup
from typing import List

HYPHEN_E_DOT = '-e .'
def get_all_requirements(file_path:str) ->List[str]:
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [line.replace("\n","") for line in requirements]
        if HYPHEN_E_DOT in requirements:
            requirements.remove(HYPHEN_E_DOT)

setup(
    name = 'mlproject',
    version = '0.0.1',
    author = 'Gaurav',
    author_email = 'gauravsinghrawat676@gmail.com',
    packages=find_packages(),
    install_requires = get_all_requirements('requirements.txt')
)