import os,sys,types,runpy,pathlib,importlib.machinery
root=pathlib.Path(os.environ['ACMOT_ROOT'])
pkg=types.ModuleType('tools')
pkg.__path__=[str(root/'tools')]
pkg.__package__='tools'
pkg.__spec__=importlib.machinery.ModuleSpec('tools',loader=None,is_package=True)
pkg.__spec__.submodule_search_locations=pkg.__path__
sys.modules['tools']=pkg
sys.path.insert(0,str(root))
script=sys.argv.pop(1)
sys.argv[0]=script
runpy.run_path(script,run_name='__main__')
