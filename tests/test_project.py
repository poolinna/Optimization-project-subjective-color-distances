import unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from data_prepare import prepare
from problem import Problem
from method import gd,cg
class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.stats=prepare();cls.p=Problem(cls.df,1,.25)
    def test_data(self):
        self.assertEqual(len(self.df),4823);self.assertEqual(self.stats['flat_duplicate_diff'],0)
        self.assertEqual(self.p.n,1436);self.assertTrue(self.df.y.between(0,7).all())
    def test_derivatives_and_spectrum(self):
        p=self.p;rng=np.random.default_rng(20261222);x=p.start+rng.normal(size=p.n);v=rng.normal(size=p.n);v/=np.linalg.norm(v);h=1e-4
        fd=np.array([(p.f(x+h*e)-p.f(x-h*e))/(2*h) for e in np.eye(p.n)])
        rel=np.linalg.norm(fd-p.grad(x))/np.linalg.norm(p.grad(x));print('gradient relative error',rel);self.assertLess(rel,1e-8)
        rel=np.linalg.norm((p.grad(x+h*v)-p.grad(x-h*v))/(2*h)-p.H@v)/np.linalg.norm(p.H@v);print('Hessian directional relative error',rel);self.assertLess(rel,1e-8)
        mu,L=p.spectral();m,l=p.bounds();self.assertTrue(0<m<=mu<=L<=l)
    def test_solution_and_repeat(self):
        p=self.p;xstar=spsolve(p.H,p.h);mu,L=p.spectral()
        x,k,t,ok,_=gd(p,p.start,1/L);self.assertTrue(ok)
        self.assertLess(np.linalg.norm(p.grad(x)),1e-6);self.assertLess(np.linalg.norm(x-xstar),1e-6/mu)
        self.assertTrue(np.array_equal(x,gd(p,p.start,1/L)[0]))
        xc,_,_,ok,_=cg(p,p.start);self.assertTrue(ok);self.assertLess(np.linalg.norm(xc-xstar),1e-6/mu)
        self.assertTrue(np.all((x>=0)&(x<=7)))
    def test_known_solution(self):
        p=Problem(self.df.assign(y=3.),1,.25);_,L=p.spectral();x,_,_,ok,_=gd(p,np.zeros(p.n),1/L)
        self.assertTrue(ok);self.assertLess(np.max(abs(x-3)),1e-6)
if __name__=='__main__':unittest.main()
