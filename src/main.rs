extern crate csv;
extern crate ndarray;
extern crate ndarray_csv;

use csv::{WriterBuilder};
use ndarray::{Array2, s, ArrayView2};
use ndarray_csv::Array2Writer;
use std::error::Error;
use std::fs::File;

const NX: usize = 80;
const NY: usize = 80;
const EPS: f64 = 1.0;
const ITERATIONS: i64 = 5000;
const ERROR: f64 = 1e-4;

fn apply_boundary(phi: &mut Array2<f64>, fixed_x: bool, fixed_y: bool,
                left_phi: f64, right_phi: f64, top_phi: f64, bottom_phi: f64) {
        
    if fixed_x {
        phi.column_mut(0).fill(left_phi);
        phi.column_mut(NX-1).fill(right_phi);
    }

    if fixed_y {
        phi.row_mut(0).fill(top_phi);
        phi.row_mut(NY-1).fill(bottom_phi);
    }
}


fn laplacian(v: &ArrayView2<f64>) -> Array2<f64> {
    let center = v.slice(s![1..-1, 1..-1]);
    let north  = v.slice(s![..-2, 1..-1]);
    let south  = v.slice(s![2.., 1..-1]);
    let west   = v.slice(s![1..-1, ..-2]);
    let east   = v.slice(s![1..-1, 2..]);

    -4. * &center + &north + &south + &east + &west
}

fn gradientx(v: &ArrayView2<f64>) -> Array2<f64> {
    let (rows, cols) = v.dim();
    let mut result: Array2<f64> = Array2::zeros((rows,cols));
    let left = v.slice(s![0.., 2..]);
    let right = v.slice(s![0.., 0..-2]);
    
    let leftborder = &v.slice(s![..,1]) - &v.slice(s![..,0]);
    let rightborder = &v.slice(s![..,-1]) -  &v.slice(s![..,-2]);
    let res = 0.5 * (&left - &right);

    result.slice_mut(s![..,1..-1]).assign(&res);
    result.slice_mut(s![..,0]).assign(&leftborder);
    result.slice_mut(s![..,-1]).assign(&rightborder);
    result
}

fn gradienty(v: &ArrayView2<f64>) -> Array2<f64> {
    let (rows, cols) = v.dim();
    let mut result: Array2<f64> = Array2::zeros((rows,cols));
    let top = v.slice(s![2.., 0..]);
    let bottom = v.slice(s![0..-2, 0..]);
    
    let topborder = &v.slice(s![1,..]) - &v.slice(s![0, ..]);
    let bottomborder = &v.slice(s![-1,..]) -  &v.slice(s![-2,..]);
    let res = 0.5 * (&top - &bottom);

    result.slice_mut(s![1..-1,..]).assign(&res);
    result.slice_mut(s![0,..]).assign(&topborder);
    result.slice_mut(s![-1,..]).assign(&bottomborder);
    result
}

fn arr_max(v: &ArrayView2<f64>) -> Option<f64> {
    v.iter().cloned()
            .max_by(|a, b| a.abs().partial_cmp(&b.abs())
            .expect("Tried to comapre NaN"))
}
    

fn main() -> Result<(), Box<dyn Error>> {
    
    let mut phi: Array2<f64> = Array2::zeros((NY,NX));
    let mut epsilon: Array2<f64> = Array2::from_elem((NY,NX), 1.0);
    let mut charge: Array2<f64> = Array2::zeros((NY,NX));

    charge.slice_mut(s![1, ..]).fill(1.0);
    charge.slice_mut(s![-1, ..]).fill(-1.0);
    epsilon.slice_mut(s![50..60,..]).fill(2.0);

    let dx: f64 = 1.0;
    let fixed_x: bool = false;
    let fixed_y: bool = true;

    let left_phi: f64 = 0.0;
    let right_phi: f64 = 0.0;
    let top_phi: f64 = 1.0;
    let bottom_phi: f64 = -1.0;

    apply_boundary(&mut phi, fixed_x, fixed_y, left_phi, right_phi, top_phi, bottom_phi);


    for i in 0..ITERATIONS {
        let phi_old = phi.clone();

        for y in 0..(NY as i32) {
            for x in 0..(NX as i32) {
                let yp = (y+1).rem_euclid(NY as i32) as usize;
                let yn = (y-1).rem_euclid(NY as i32) as usize;
                let xp = (x+1).rem_euclid(NX as i32) as usize;
                let xn = (x-1).rem_euclid(NX as i32) as usize;
                let y = y as usize;
                let x = x as usize;

                let charge_term: f64 = 0.25 * charge[[y,x]] * dx*dx / (EPS * epsilon[[y,x]]);
                let lapterm: f64 = 0.25*(phi_old[[yn,x]] + phi_old[[yp,x]] +
                                phi_old[[y,xp]] + phi_old[[y,xn]]);
                let divterm: f64 = 0.0625 * ((epsilon[[yp,x]] - epsilon[[yn,x]])*(phi_old[[yp,x]] - phi_old[[yn,x]]) + (epsilon[[y,xp]] - epsilon[[y,xn]])*(phi_old[[y,xp]] - phi_old[[y,xn]])) / epsilon[[y,x]];
                phi[[y,x]] = charge_term + lapterm + divterm;
            }
        }
        apply_boundary(&mut phi, fixed_x, fixed_y, left_phi, right_phi, top_phi, bottom_phi);


        let diff = &phi - &phi_old;
        if arr_max(&diff.view()) < Some(ERROR) {
            println!("Error below tolerance");
            break;
        }
 
        if i % 100 == 0 {
            println!("Iteration {}", i);
            println!("Error: {:?}", arr_max(&diff.view()));
        }       


    }



    let ex = gradientx(&phi.view());
    let ey = gradienty(&phi.view());

    // Save Results

    {
        let file = File::create("phi.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&phi)?;
    }

    {
        let file = File::create("charge.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&charge)?;
    }

    {
        let file = File::create("epsilon.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&epsilon)?;
    }

   
    {
        let file = File::create("Ex.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&ex)?;
    }
    
    {
        let file = File::create("Ey.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&ey)?;
    }


    println!("Finished");

    Ok(())
}
