extern crate csv;
extern crate ndarray;
extern crate ndarray_csv;

use csv::{ReaderBuilder, WriterBuilder};
use ndarray::{array, Array, Ix2, Array2, s, ArrayView2};
use ndarray_csv::Array2Writer;
use std::error::Error;
use std::fs::File;

const NX: usize = 50;
const NY: usize = 50;
const EPS: f64 = 1.0;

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

//fn gradientx(array: &Array2<f64>, dx: f64) -> Array2<f64> {
//    let x_forward: ArrayView2<f64> = array.slice(s![2.., ]);
//    let x_backward: ArrayView2<f64> = array.slice(s![..array.len()-2, 0..array.len()]);
//    
//    &x_forward + &x_backward
//
//}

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

fn main() -> Result<(), Box<dyn Error>> {
    
    let mut phi: Array2<f64> = Array2::zeros((NY,NX));
    let epsilon: Array2<f64> = Array2::from_elem((NY,NX), 1.0);
    let charge: Array2<f64> = Array2::zeros((NY,NX));
    let test_array: Array2<f64> = Array::from_shape_fn((20,30), |(row, col)| {
    ((row as f64) / 5. + 0.5).sin() + ((col as f64) / 5. + 0.5).sin()});

    let test_lap = laplacian(&test_array.view());

    println!("{}", test_array);

    let iterations: u32 = 1000;
    let tolerance: f64 = 1e-4;
    let dx: f64 = 1.0;
    let fixed_x: bool = true;
    let fixed_y: bool = false;

    let left_phi: f64 = 0.0;
    let right_phi: f64 = 5.0;
    let top_phi: f64 = 0.0;
    let bottom_phi: f64 = 0.0;

    apply_boundary(&mut phi, fixed_x, fixed_y, left_phi, right_phi, top_phi, bottom_phi);



    println!("{}",phi);
    println!("0 - 1 % 10 = {}", (0-1) % 10);

    for i in 0..iterations {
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

    }


    let test_grad = gradienty(&test_array.view());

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
        let file = File::create("test.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&test_array)?;
    }

    {
        let file = File::create("test_lap.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&test_lap)?;
    }

    {
        let file = File::create("test_grad.csv")?;
        let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
        writer.serialize_array2(&test_grad)?;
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
    //let ex: Array2<f64> = gradientx(&phi, 1.0); 


    //println!("{}", ex);
    println!("Finished {} iterations", iterations);

    Ok(())
}
